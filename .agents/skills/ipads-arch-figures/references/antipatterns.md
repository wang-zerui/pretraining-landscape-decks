# Antipatterns — model habits that real figures never show

Found by adversarially redrawing corpus figures blind and diffing against the
authors' originals (FLAC/FAST24, gCROP/SoCC24, WeBridge/SIGMOD24, …). Check every
draft against this list BEFORE rendering, and again on the rendered PNG.

## A. Content that must NOT be in the figure

1. **Performance numbers and benefit claims.** Never write "avoids ≤96% copy cost",
   "3.2× faster", "cuts latency 40%" inside a diagram. Authors put results in eval
   plots and prose; diagrams show *structure and mechanism only*. The only numbers
   allowed: identifiers (GPU0, Layer 10, P0ᵥ₁), counts/state that ARE the mechanism
   (BS = 16, IV = 3, Score=2, buffer depth 0…4), and hardware capability specs in a
   legend ("NVLink, 25 GB/s"-style). One more exception: a *motivation figure whose
   explicit subject is a measured cost breakdown* may print per-step time/memory
   (its caption must announce it, e.g. "Time and memory usage for each step are
   shown…"). Red text names *problems or mechanisms* ("SLO violation", "2-Phase
   flushing") — never advantages. If you feel the urge to justify the design, that
   sentence belongs in the caption.
2. **Prose punctuation.** Labels are noun phrases: no sentence commas, no
   semicolons, no trailing periods, no clause structure. "(heterogeneous page
   table, kernel)" → "(Heterogeneous Page Table in Kernel)" — prefer prepositions
   (in/with/for/on) over commas. Allowed punctuation: `(…)` for examples/section
   refs, `/` for alternatives ("select/update/…"), `.` in API syntax and in the
   "1. Verb" step form, `:` in legend entries, `?`/`!` in short problem callouts,
   `&`. If a label needs a comma, it is a caption sentence in disguise — shorten it.
3. **Explanations of why the design is good.** "pages attached, not copied" as a
   floating annotation = caption material. In-figure text states WHAT things are
   ("Zero-Copy Write", "On-demand restore"), not why they win. Distinct and ALLOWED:
   an *event callout* narrating the depicted moment in a dynamics/timeline figure —
   ≤ 1 short sentence, colored, with a leader arrow to the event ("The long frame
   produces three janks in a row", "Consume rendered buffers when a long frame
   appears"). Test: does it describe what is happening HERE (ok) or advertise the
   design (caption)?
4. **A title inside the figure.** The LaTeX caption is the title.

## B. Redundancy

5. **Double-encoding a step** — either a badge ❶ on the arrow OR a text label
   "1. Launch" beside it, never both a badge and a separate word for the same step.
6. **Badge inflation.** Numbered steps only when the figure narrates a sequence the
   caption walks through. Static architecture (components + data paths) gets NO
   numbers — labeled arrows suffice (WeBridge has zero badges).
7. **Repeating the container's name inside children**, or labeling the obvious
   (an arrow from "App" into "Kernel" needs no "syscall" label unless the call
   name matters).

## C. Color

8. **Fill-color variety for its own sake.** Default scheme: the paper's NEW
   components get ONE highlight fill (e.g., green or yellow); everything
   pre-existing is white/gray. Use 3–4 fills only when the caption needs a real
   taxonomy ("colors imply isolation classes") — then add a legend. Never one
   color per box just to look lively.
9. **Coloring big containers.** Large regions: white, pale tint, or dashed border
   with pale tint. Saturated pastels belong on small component boxes.
10. **Random accent colors on arrows.** One color per *flow/phase*, and the label
    text matches its arrow's color (red restore path + red "Delegation" label).
    Black is the default for everything un-narrated.

## D. Typography

11. **Italic flow labels.** Arrow/artifact labels ("Recorded Paths", "call sp(…)")
    are plain roman. Italic = side commentary and roles. Bold(+color) = named
    mechanisms and container titles. Don't italicize by reflex.
12. **Oversized text-hugging failures.** Estimate width: Helvetica ≈ 0.50 × size
    per char (bold 0.55), Menlo ≈ 0.60 × size. Verify on the PNG; two-line labels
    are normal and better than shrinking below 6.5pt.

## E. Layout

13. **Tunnel arrows.** A long straight arrow must not pass through unrelated boxes
    (check every crossing on the PNG). Fix by rerouting (H/V bends around), or
    better, by moving the endpoints adjacent.
14. **Shared-corridor label pileup.** When several arrows run parallel, dedicate a
    whitespace BAND between the containers (WeBridge leaves ~28pt); spread the
    arrows horizontally; each label sits in its own clear space beside its arrow
    (stacked two-line labels welcome). Halos are a last resort, not a layout plan.
15. **External systems buried centrally.** Databases, clients, remote services sit
    on the figure's perimeter, nearest their peers, often as a small icon with the
    label outside the icon.
16. **Every layer drawn full-width.** Area ∝ conceptual importance, not text
    length. A shim library is a thin strip; the address-space/mapping that the
    paper is about gets the biggest region (FLAC: FS is a tiny strip, page bands
    dominate).
17. **Forcing one global flow direction.** Optimize adjacency per panel: gCROP's
    checkpoint panel flows bottom-up so Image Storage lands next to the restore
    panel's Load step. Short arrows beat uniform direction.

## F. Missing idioms (authors do this — don't forget to)

18. **Concrete worked mini-example.** Cells carry instance labels (P0ᵥ₁, P1ᵥ₀,
    IV = 3, Q1–Q3) instead of rows of anonymous empty squares; stale/old versions
    grayed. A diagram that could be a template for any paper is too generic.
19. **Draw the core relation exhaustively.** If the mechanism IS a mapping,
    draw all its instance arrows (virtual→physical for every shown cell), not one
    token arrow.
20. **§-refs on mechanism labels** ("Recorder (§4.1)", "(§5) / (§7)") — the
    overview figure indexes the design sections.
21. **Small skeuomorphic icons for artifacts**: document with folded corner for
    files/images, disk stack for DBs, chip for CPU. Sparingly, recognizable shapes
    only.
22. **Container titles are flexible**: top-left, top-center, or bottom-center
    inside dashed groups; band labels can sit rotated on the left edge
    ("Virtual Pages" / "Physical Pages" as blue bold row headers).

## G. Mechanism-figure precision (round-2 findings)

23. **One-representative-arrow syndrome.** If N things map/feed/reduce, draw all N
    arrows: every virtual→physical mapping, every score converging into the Top-K
    box (fan-in), every block emitting its rep-vector. One token arrow miscommunicates
    the mechanism. (Recurring blind spot — check explicitly.)
24. **Prose where an operator belongs.** Per-element math ops are small ⊗ / ⊕
    circle nodes ON the wire (legend: "⊗ Vec dot"), one per application site —
    Q's line threads through all three ⊗ nodes. Reductions with fan-in
    (Top-K, merge) are a small labeled box with all inputs converging.
25. **Verbs in boxes.** Transitions label arrows ("Encrypt →"), they don't get
    component boxes — a box is a place, an arrow label is an action. (Exception:
    fan-in reduction boxes per rule 24.)
26. **Shape blindness.** Data blocks = rects; scalar values = circles; operators =
    ⊗ nodes / tiny boxes. Don't put a score into a data-block-shaped rect.
27. **Fill as the only category encoding.** Type/category can be a THICK COLORED
    BORDER around a group of white cells (keeps cell content visible); fills then
    encode state. Good when cells need both a type and a content/state.
28. **Placeholder variables (P1, m₂, X) in legend equations.** Bind equations to
    the diagram by REUSING its glyphs: "🔒a = AES(key_CPU, IV=1, ✉)" where ✉ is the
    exact payload icon drawn in the figure. Icon-as-variable beats invented tokens.
29. **Structure-only comparison figures.** When a before/after comparison argues
    DYNAMICS (slow/idle/wasted/fast), show state: segmented progress pills, 💤 on
    idle components, a filled red "⚠ PROBLEM" tag INSIDE the victim container,
    small metaphor icons (truck = offload). Dry boxes under-communicate; concept
    figures are the one place icons/emoji earn their space.
30. **Identical twin labels.** The same word labeling two parallel arrows near each
    other (or flanking a divider) visually merges ("marking marking") — label once,
    or offset clearly with each in its own whitespace.
31. **Index/tick labels in arrow corridors.** Block indices (0…4) and axis-ish
    labels need their own clear band (authors put them BETWEEN the K and V rows,
    shared by both); never squeezed under a row that sprouts arrows.
32. **Margin-state economy.** Party lanes carry their state in the left margin
    ("CPU / IV = 3" under the lane name); mechanism figures split the width:
    diagram left, legend + equations right.

## H. Workflow and timeline figures (round-3 findings)

33. **Operator-centric pipelines (artifacts named once, then dropped).** Corpus
    workflow figures are ARTIFACT-centric: each data artifact is a small typed chip
    (folded-corner doc = file/query/SQL, cylinder stack = DB instances, grid = result
    table) that REAPPEARS identically in every phase it flows through (SQLDriller:
    the yellow "Candidate SQLs" chip shows up in all 3 phases). Artifact type keeps
    one consistent fill; the reader tracks data by shape+color, not by re-reading.
34. **One-color-fits-all in workflows.** The working two-family palette: OUR
    components in one color (blue/green boxes), DATA artifacts in a second
    (yellow/cream chips), external inputs gray. That is not "color variety" —
    it is the component/artifact split.
35. **Thin arrows between phases.** Stage hand-offs between phase containers get
    FAT HOLLOW block arrows (⇨); thin arrows live inside phases. Phase containers:
    dashed border, "Phase N: Name" bold-italic title with "(Sec. N)" ref, left→right.
36. **Timeline lanes without the state variable.** A timeline must include a lane
    for the state the mechanism manipulates (buffer-queue occupancy as a step curve
    with small numbers 0…4), not just task rects — the state lane IS the argument.
    Also: identity-tracking colors are SATURATED (pastels wash out at 3–6pt bars);
    the troublemaker entity itself is dyed red; per-event labels repeat in situ
    ("Jank" written in each janked slot); stage names sit between dashed vertical
    dividers spanning the lanes; the time axis is explicit (tick lane or arrow
    labeled "timeline"); panel labels may sit top-left to save height.
37. **Unmarked external dependencies.** Third-party models/services get a tiny
    recognizable icon (neural-net glyph on "Base Model", LLM logo in a simulator
    box) — marking what is NOT ours.

## I. Column-span regime errors

38. **Designing one span and rescaling to the other.** A 505pt draft included with
    `width=\columnwidth` halves every stroke and shrinks 8pt text to ~4pt; a 240pt
    draft in `figure*` looks bloated. Author AT the final width, always.
39. **Wrong regime shape.** Double-column figures are wide and short (w:h 2.6–5;
    corpus max ≈ 5.5, almost never taller than 2.2) — don't stack panels vertically
    there; spread them. Single-column figures may be tall (w:h down to ~0.9 for
    stacked panels/protocol chains) — don't cram 3 panels side by side into 240pt;
    stack them or promote to `figure*`.
40. **One font scale for both spans.** Single column: labels 6.5–7.5pt, titles
    7.5–9pt. Double column: labels 7–8pt, titles 9–10pt. A double-column figure
    with 6.5pt labels wastes its width; a single-column figure with 9pt labels
    fits four words per box.

## Pre-render self-check (add to the QA loop)

- Scan every `<text>`: any comma/semicolon/period that isn't API syntax, "1. Step",
  or an ellipsis? Any %/×/latency/bandwidth number that is a *result*?
- Count fills: >2 pastel fills → justify each against rule 8 or cut.
- Count badges: does the caption narrate that sequence? If not, remove.
- Trace every arrow: crossings with unrelated boxes? label in its own whitespace?
  Duplicate twin labels about to merge? Index labels clear of arrow corridors?
- For every N-ary relation (mapping, fan-in, per-element op): are all N arrows /
  operator nodes drawn, or did you draw one token arrow?
- Is there at least one concrete instance label where cells/rows appear?
- Verbs: any transition living in a box that should label an arrow instead?
