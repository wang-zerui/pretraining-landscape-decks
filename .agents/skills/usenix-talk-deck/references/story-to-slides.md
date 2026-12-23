# From the IPADS story to a slide sequence (the expanded storyline)

The corpus skeleton (`architecture.md` §B, ~25 logical slides) tells you *where* things go; on its own it
produces decks that are short and abstract: one slide per beat, a mechanism told as "Module A → Module B"
bullets, an insight with no measured fact under it. This chapter is the fix. It takes the paper's story
from `ipads-storytelling` (master plot, nine-beat tension curve, threading) and unfolds every beat into
the slides needed to *explain* it on stage, with a figure wherever something has to be understood rather
than read.

Read `<skill-dir>/../ipads-storytelling/references/IPADS-STORYTELLING.md` Parts 1-3 before planning.
This chapter assumes its vocabulary (master plot P1-P8, villain, dark moment, turn, McGuffin noun, tags).

## A. Plan the story before the slides (Step 1a)

Write this story card at the top of `deck.md` as an HTML comment, from the paper's intro and §2:

```
<!-- story:
plot: P2 unnoticed fact (+P1 indictment as fusing device)
mcguffin: "parameter-centric memory"          # the coined noun the talk realizes
villain: request-centric KV allocation         # structural, never a rival system
bar: TTFT SLO 1 s                               # the requirement the pain number violates
pain: 239x TTFT spike under bursts              # beat 2, in the metric the eval reports
suitors: migrate (dies: 2.1 s), swap (dies: PCIe 32 GB/s), overprovision (dies: 3x cost)
dark: free memory now, but every byte is in use -> impossible?
turn: 76% of parameters are replicated across GPUs (measured, §2.3)
tags: ❶ drop replicas safely  ❷ restore without stalls  ❸ keep batches balanced
release: 12.7-72.2x lower P99 TTFT (same unit as pain)
url: github.com/...
-->
```

If any line is empty, the talk is not ready: go back to the paper (or ask the author). An empty `turn`
with a measured number is the most common hole — that is what makes a deck abstract (ANTI-STORY 5).

## B. Beat → slides → figure (15-minute default, ~34 logical slides)

| # | Beat (ipads-storytelling) | Slides | Each slide's job | Figure (drawn with ipads-arch-figures unless noted) |
|---|---|---|---|---|
| 0 | Title | 1 | title, authors, logos | — |
| 1 | Prosperity / hook | 1 | the trend or bedrock the audience already believes; adoption name-drops, no capability statistic | workload/pipeline picture or logos; a stack or deployment sketch |
| 2 | Bar + betrayal with a number | 1-2 | state the bar (SLO, budget) *then* the pain number that violates it | `%% big:` number, or a timeline with the violation hatched red (ipads-data-charts for a measured curve) |
| 3 | Background primer | 1-2 | only the vocabulary the mechanisms need: the pipeline / memory layout / protocol the talk will modify | **arch figure** of the baseline system, drawn so that later slides can reuse its geometry |
| 4 | Escalation | 0-1 | blast radius: who else suffers, "worse still" | chart or screenshot |
| 5 | Failed-suitors ladder | 2-3 | one slide per prior approach; each **dies by a number on your metric**; last corpse holds your ingredient | **arch figure** of how the suitor works on the running example, with the failure point marked red; or a small chart |
| 6 | Villain unmasked | 1 | name the structural root cause as a noun phrase; "neither X nor Y, but Z" for P5 | **root-cause figure**: timeline with idle bubbles, layout showing the mismatch, dependency chain |
| 7 | Dark moment | 1 | make the requirement sound impossible (pincer, dilemma, arithmetic cliff) | **dilemma figure**: two-horned panel, or a bar showing required ≫ available |
| 8 | Turn: the measured fact | 1 | "We observe …" + the number, from the paper's characterization | measured chart (ipads-data-charts) with the striking region highlighted |
| 9 | Turn: the insight | 1 | one boxed sentence that converts the fact into a design principle; coin the McGuffin noun | **before/after figure** on the running example (existing vs ours, two panels) |
| 10 | Humility re-tension | 1 | "Simple idea, but…" + challenges ❶❷❸, each one line, each paired with the mechanism name that answers it | small table or three tiles; tags in accent |
| 11 | Overview | 1 | the one architecture every later slide zooms into; mechanism boxes carry their tags | **overview figure** with ❶❷❸ badges; build boxes in tag order if the flow matters |
| 12 | Quest ❶ | 3-5 | see §C; repeated per tag | **mechanism figures with builds** |
| 13 | Quest ❷ | 3-5 | | |
| 14 | Quest ❸ | 2-4 | | |
| 15 | Putting it together | 0-1 | the running example end-to-end with all mechanisms on | **timeline / workflow figure**, overview geometry |
| 16 | Eval setup + questions | 1 | testbed, baselines, workloads in ≤ 3 lines; 3-4 questions mirroring the intro's claims | — |
| 17 | Release in the wound's currency | 1-2 | end-to-end result in the **same unit** as beat 2; headline carries the number | chart (ipads-data-charts), ours highlighted, baselines gray |
| 18 | Breakdown stamped with tags | 1-2 | contribution of ❶, ❷, ❸ separately ("❶ alone: 3.1×") | stacked/ablation bars labeled with the tags |
| 19 | Overhead / sensitivity / limits | 1 | the honest cost | chart |
| 20 | Summary | 1 | problem + pain, insight, ❶❷❸ with numbers, URL/QR, "Thanks" | — (or the overview figure shrunk) |

Totals: 15 min ≈ 32-36 logical slides (≈ 45-55 PDF pages with builds). 12 min: drop beat 4, keep two
suitors, quests 3/3/2, one result slide fewer → ≈ 27-30. 20 min: four slides per quest, a second
characterization slide in beat 8, a production/deployment slide in the eval → ≈ 40-44. Never cut beats 6,
7, 8, 9 — they are what makes the design read as inevitable instead of invented.

Pacing check: insight (beat 9) lands at 30-35% of the deck; eval setup at 70-75%.

## C. The quest: how one mechanism unfolds (3-5 slides per tag)

`ipads-storytelling` Part 3: design sections "read as a quest" — re-invoke the danger, let the strawman
fail on stage, then resolve. On slides that is a fixed four-step sequence, all on **the same running
example and the same figure geometry**, so the audience watches one picture change:

1. **Re-invoke the challenge (quest opener).** Headline restates the tag as the problem *on the example*:
   "❶ Dropping a replica breaks in-flight requests". Figure: the running example at the moment it goes
   wrong, failing element red. Notes say why the obvious thing does not work.
2. **Strawman fails on stage (optional but strong).** "Naive: drop on demand — stalls 800 ms". Same
   figure, naive action in gray/red, the cost marked. Cite the paper's measured number; never invent one.
3. **The mechanism, step by step (1-2 slides, 2-4 builds each).** Headline = role + what it does:
   "❶ Replica directory: reclaim only shards with a live copy elsewhere". One figure split into build
   states with `scripts/svg_builds.py`: state 1 the setting, state 2 our action in blue with badge ❶,
   state 3 the resulting state (green / accent fill). Finished steps dim (`data-dim-after`), the live stage
   gets emphasis (`data-hot`). If the mechanism has a correctness argument, give it one slide with the
   invariant in a callout and a figure of the corner case.
4. **Verdict (optional).** One sentence with a forward-cited number ("❶ removes the 2.1 s stall — §6.3"),
   as a callout on the last build state rather than its own slide when time is short.

Rules for the quest:
- Same toy everywhere: name the objects (R1-R4, GPU0/GPU1, page 0x3a, shard P2) on the background slide
  and keep the names, positions, and colors fixed until the summary.
- The headline carries the tag glyph; the overview box with that tag is what the audience should picture.
- At least one quest slide per tag has ≥ 2 build states; a mechanism told without a moving figure is the
  "too abstract" failure.
- Speaker notes narrate the figure in reading order ("R2 arrives… GPU0 is full… instead of waiting, we…"),
  60-120 words per mechanism slide. The slide stays sparse; the notes carry the explanation.

## D. Threading on slides

- **Tags.** ≤ 4 glyphs (❶❷❸) coined on the challenge slide; reused in the overview badges, every quest
  headline, the breakdown chart's labels, and the summary bullets. `build_deck.py` warns when a tag on the
  challenge slide never reaches a mechanism slide or a result/summary slide.
- **Currency.** The beat-2 pain number and the beat-17 headline number use the same unit and scale.
- **The McGuffin noun.** Coined on the insight slide, appears in the overview title and the summary.
- **Questions.** Eval-setup questions mirror the intro's claims in the same order; each result headline
  answers one of them.
- **Recap opener.** After a long quest, the next quest's first slide may open with one line recalling
  the overview with the finished part dimmed (the corpus "persistent architecture with the live stage
  highlighted", `visuals.md` rule 30).

## E. Concreteness checklist (the "too abstract" fixes)

Run before building; each "no" is a slide to rewrite.

- [ ] Every Act-I slide (beats 2-8) carries a number from the paper's §2/§3, with its configuration.
- [ ] The insight slide states a measured fact, not "we can combine A and B".
- [ ] The background figure shows the concrete objects the mechanisms will touch.
- [ ] Each suitor slide shows *how* it fails on the running example, not only that it fails.
- [ ] Every mechanism slide has a figure; no slide in beats 3, 5-9, 11-15 is bullets only.
- [ ] Every mechanism figure uses the named toy objects and the overview's geometry.
- [ ] ≥ 1 build sequence per tag; ≤ 4 states each.
- [ ] Mechanism headlines say what the mechanism *does* (verb + object), not what it *is* ("Scheduler").
- [ ] Speaker notes exist for every slide in beats 3-15 and explain the figure step by step.
- [ ] The result headline uses the pain number's unit; the breakdown is stamped with the tags.

## F. Anti-patterns specific to the expanded storyline

1. **Expansion by text.** Lengthening the talk by adding bullets or "(cont.)" slides. Expand by adding
   *figure states* and *suitor/strawman slides*; the 36-word target still holds.
2. **A new toy per slide.** Each mechanism drawn on a different abstract example; the audience re-learns
   the picture every time. One running example.
3. **Figures that state results.** Speedups inside the arch figure (ipads-arch-figures hard rule); the
   number goes in the headline or the callout.
4. **Challenges before the insight** (ANTI-STORY 6) — on slides this shows up as a "Challenges" slide
   right after the problem; move it after the insight slide.
5. **The rival as villain** (ANTI-STORY 4) — a suitor slide titled "vLLM is slow". Title it by the
   structural cause: "Request-centric allocation must evict whole requests".
6. **Paper figure transplant.** The paper's 240pt figure scaled up: 7pt labels become 20pt-looking blobs
   with paper-density content. Redraw at slide scale (`slide-figures.md`).
