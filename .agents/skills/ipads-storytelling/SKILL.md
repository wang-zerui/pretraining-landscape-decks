---
name: ipads-storytelling
description: Construct and audit the narrative arc of a systems paper in the SJTU-IPADS style — master plots, tension curve, story threading, hooks and closers — distilled from 80 IPADS papers (OSDI, SOSP, NSDI, ATC, EuroSys, FAST, ASPLOS, 2023–2026). Use when the user plans a paper's story before writing (what's the plot, insight, villain, stakes), restructures an introduction or full paper whose logic feels flat or unconvincing, asks "what story is this paper telling", "how should I motivate this", "is my intro compelling", or wants a narrative/story audit; also for choosing hooks, section titles, challenge tags, or conclusions. For sentence/section-level mechanics (phrasing, stock moves, grammar) use ipads-writing-style instead; this skill is for the story layer above it.
---

> Path convention: `<skill-dir>` means the directory this SKILL.md was loaded from; sibling skills (e.g. other ipads-*/usenix-* skills) live next to it as `<skill-dir>/../<name>`. The paper corpus is the private GitHub repo `wang-zerui/ipads-figures-pdfs`, reached through `<skill-dir>/scripts/ipads_corpus.py` (see the corpus section below); skip the corpus steps when it is not reachable.

# IPADS storytelling (plots, tension, threading, hooks)

The IPADS meta-plot is two acts: Act I *diagnostic* (what's wrong and precisely why) + Act II *generative* (a measured observation that yields the design almost for free), joined by a flagged pivot ("Fortunately, we have observed…", "Our key insight is…"). Challenges come **after** the insight — the rest of the paper reads as execution, not doubt.

## One paragraph, one job

Each beat has an owner and a budget. State the beat's job in one clause before writing, list what later beats own, and cut everything owned later. The wound beat gives the number at the metric the evaluation reports and one sentence on why it is the bound, in 3–5 sentences; causes, their numbers, and the prior-work critique come in their own beats. A fact stated twice in the intro is a density bug. Corpus anchors: Quark P2 (four sentences, one number, causes deferred to "We deconstruct ..."), OSDI'26 Zheng P2 (three cited numbers, pivot deferred to P3). Details: `<skill-dir>/../ipads-writing-style/references/DOs-and-ANTI-IPADS.md` Part 2C item 18.

## The full guide

Read `references/IPADS-STORYTELLING.md` before any non-trivial story work. Structure:
- **Part 1** — the eight master plots (P1 conventional-wisdom indicted, P2 the unnoticed fact, P3 the hidden slack window, P4 old dream/new substrate, P5 root-cause detective, P6 missing first-class citizen, P7 embarrassingly simple, P8 expedition into the wild), with beats, member papers, blending rules, and page-one legibility markers
- **Part 2** — the nine-beat tension curve (prosperity → betrayal-with-a-number → escalation → failed-suitors ladder → villain unmasking → dark moment → the turn → humility re-tension → release in the wound's own currency) + variants (two-wave, discovery-led, production-indictment, catechism) + three reproducible rules
- **Part 3** — threading beyond the intro (intro asserts / motivation measures; design as quest; 9 continuity devices ranked; eval as trial; 3 epilogue modes; the jwmalloc ❶–❹ worked example; transferable recipe)
- **Part 4** — hooks and closers (first-sentence taxonomy, abstract-vs-intro divergence rule, closing-move taxonomy, narrative section titles)
- **Part 5** — 13 ANTI-STORIES (narrative anti-patterns)
- **Part 6** — story-review checklist

The skill-local `references/IPADS-STORYTELLING.md` is the canonical copy of the guide.

## Mode A — planning a paper's story (before or during writing)

Interview the material (ask the user only for facts you cannot infer):
1. **Pick the master plot** (Part 1). What is the paper's strongest asset — an unnoticed measured fact (P2)? a root-cause autopsy (P5)? production traces (P8)? an over-strict convention (P1)? a slack window (P3)? Blends need a fusing device: the indictment must create the vacuum the observation fills.
2. **Cast the roles**: the coined McGuffin noun (the "X-centric"/"lock fission" concept the paper realizes); the structural villain (a design decision / mismatch / era's assumption — never a rival system); the stakes bar (the SLO or budget the pain number violates).
3. **Lay the nine beats** (Part 2): pain number within 150 words; suitors ordered so the last corpse holds the ingredient; dark moment exactly one paragraph before the turn; turn = a measured fact, not an idea; three (occasionally two) challenges after it, each with a §-promise; release in the same unit as the pain.
4. **Plan the threads** (Part 3 recipe): ≤4 coined tags; §2 upgrades each intro assertion to a measurement; design sections named after challenge sections; title words in ≥2 section names; eval questions mirror intro claims and stamp verdicts with tags + exact numbers; epilogue = echo-with-numbers, confession, or sequel-for-the-coined-noun.
5. **Choose the hook pair** (Part 4): abstract fires the twist in sentence 1; intro re-derives it from shared ground (trend/bedrock/definition hook); the killer statistic is the second beat, almost never the first; open-source URL closes the intro, not the conclusion.

## Mode B — auditing an existing draft's story

1. Reconstruct the draft's beat map: for each intro paragraph, label its beat (prosperity / betrayal / escalation / suitor / villain / dark moment / turn / challenge / release). Missing or out-of-order beats are the top findings.
2. Run the 13 ANTI-STORIES (Part 5): swappable opening; unquantified closer; release in the wrong currency; rival-as-villain; insight-as-idea (no measured fact in the turn); challenges before the insight; §2 replaying the intro verbatim; dropped threads (tags/promises never closed); turn without a dark moment; unearned vision ending; statistic as first sentence; plot soup; stakes without a bar.
3. Trace the threads: list every coined tag/§-promise in §1 and check each is re-derived in §2, re-invoked in design, and stamped in the eval.
4. Report as a beat map + thread table + anti-story findings with line refs; propose the minimal restructuring (often: reorder beats, add the dark moment, convert one design decision into a measured observation) before any rewording.
5. For sentence-level fixes that follow, hand off to `ipads-writing-style`.

## Abstracts

The abstract's compressed version of the nine beats (eight moves, four archetypes, fourteen template abstracts) lives in the `ipads-abstract` skill; hand off there once the intro's beats are fixed.

## Quick reference (for small consultations)

- **Plot tells on page one**: title type (thesis-title=P1/P7, "Revisiting"=P4, "in the Wild"=P8, metaphor=P2); abstract sentence 2–3 declares the shape; one killer stat in ~20 lines; the coined noun; P5's "neither X nor Y, but Z" exoneration sentence.
- **The turn must scavenge or invert**: idle resource lying in plain sight (replicated params, idle fabric, idle cores) or a weakness inverted (GPU opacity → API-level seams; an accelerator repurposed as a brake).
- **Strong close** = numbers + deployment/limits/sequel-of-the-coined-noun. **Weak close** = "evaluation confirms the advantage" boilerplate.

## Corpus access

For how a beat carries its numbers (ranges with the configuration, the bridge from a per-unit number to the batch- or system-level metric, two to four numeric items per paragraph) and for the corpus scan recipe that measures any such question, see `<skill-dir>/../ipads-writing-style/references/NUMBERS-AND-EVIDENCE.md`.

Same corpus as `ipads-writing-style`: the 80 English papers analyzed, reached through `scripts/ipads_corpus.py`:

```bash
CORPUS_DIR="$(python3 <skill-dir>/scripts/ipads_corpus.py root)"   # files/<zoteroid>/<stem>.pdf, fulltext/<zoteroid>_<stem>.txt
python3 <skill-dir>/scripts/ipads_corpus.py sample <seed> 3   # seeded random pick (prints zoteroid, stem, pdf)
python3 <skill-dir>/scripts/ipads_corpus.py text <stem>       # path of one paper's plain text
```

The first `root` clones the private GitHub repo `wang-zerui/ipads-figures-pdfs` (80 English PDFs; `$IPADS_PDFS`, default `~/ipads-figures-pdfs`) and extracts it with pypdf into a persistent cache (`$IPADS_CORPUS`, default `~/.cache/ipads-corpus`, ~2 min once). In a Claude cloud session, attach the repo first (`add_repo` owner `wang-zerui`, repo `ipads-figures-pdfs`), clone it as that tool says, and `export IPADS_PDFS=<clone dir>`. PDFs are in `$CORPUS_DIR/files/<zoteroid>/`, plain text in `$CORPUS_DIR/fulltext/`; read them to see how a real paper executes a beat. If the repo cannot be reached, rely on the `references/` guide alone.

**Sampling rule (author's instruction, 2026-09-04): whenever a beat needs to be checked against the originals, read at least five papers, two topically related to the paper being written and three chosen at random from the corpus (seeded shuffle, state the seed), and quote each verbatim.** Do not let the same few favorites stand in for the corpus. Report what the five do the same and where they differ before recommending a frame.
