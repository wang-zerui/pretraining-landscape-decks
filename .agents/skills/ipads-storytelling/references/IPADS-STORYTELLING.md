# IPADS Storytelling
## The narrative layer of the SJTU-IPADS house style — plots, tension, threading, hooks

Companion to `DOs-and-ANTI-IPADS.md` (which covers sentence/section *mechanics*; this covers the *story*). Mined from the same 80-paper corpus (2023–2026) via four analysis lenses: story archetypes (20 papers), tension beat-maps (10 full intros), narrative threading (8 papers read end-to-end), and openings/closings (25 papers). Quotes verbatim.

**The thesis — the two-act meta-plot.** Nearly every IPADS intro is Act I *diagnostic* (what's wrong and precisely why) + Act II *generative* (an observation that yields the design almost for free), joined by a lexically flagged pivot: "an unnoticed observation" (KunServe), "Fortunately, we have observed" (PowerInfer), "Key insight." (FissLock, PhoenixOS), "Our key insight is" (vBPF, FlowANN). The design section then reads as *inevitable, not inventive*. Challenges are always enumerated **after** the insight — casting the rest of the paper as execution, not doubt.

---

# PART 1 — The eight master plots

**P1. Conventional wisdom indicted.** A long-standing practice is named, measured on page one, and declared harmful — or, in the distinct IPADS sub-flavor, **"the overly-X constraint"**: not *wrong* but *stricter than the semantics require*; the slack becomes the design space. Beats: name the orthodoxy + its pedigree ("has long been considered") → a first-page measurement that indicts it → reversal thesis in "we argue/we found" voice.
- FalconFS: "client-side state… is not only ineffective but also consumes valuable memory resources"
- SwitchFS: "synchronous updates are overly conservative" · FlowANN: "this conventional view of step-level dependency is overly strict"
- KunServe: "adjusting KVCache does not fundamentally resolve the queuing issue"

**P2. The unnoticed fact** — the group's signature plot. A property everyone's data contained but nobody used, quantified with one striking statistic, then converted 1:1 into a mechanism. Sub-variant: **the false dichotomy** (PICKER: a third category existed between "idempotent" and "non-idempotent"). Beats: field stuck in a dilemma → "we observed/discovered that X" + killer number → mechanism = the statistic operationalized.
- PowerInfer: "neuron activation in an LLM follows a skewed power-law distribution" (→ hot/cold split)
- KunServe: "an unnoticed observation that model parameters are commonly replicated across GPUs" (→ drop replicas)
- RhymeRL: "a previously overlooked observation: rollout responses exhibit remarkable similarity across adjacent training epochs" (→ history as draft)
- RASK: "write requests exhibit a strong tendency to target continuous block ranges" (→ range-as-a-key)

**P3. The hidden slack window** — a recurring IPADS micro-plot. Two events everyone treats as adjacent/atomic are separated by a measurable gap; defer or overlap work inside it, then prove semantics survive. Beats: operation treated as synchronous/atomic → measure the window → exploit + correctness argument.
- PICKER: "a unique time window between its submission and execution—a launch-time period when arguments are already bound"
- Copier: "a sufficient time window between data being copied and used… Copy-Use window"
- SwitchFS: "directories are typically not read immediately after being updated"
- Correctness closers: FlowANN "mathematically proven that deferred discoveries do not compromise search accuracy"; Copier "formally verify the semantic equivalence."

**P4. Old dream, new substrate.** Revive an established abstraction (SSI, aggregated cache, concurrent C/R, lock service) on a substrate (CXL, NVLink, switches, GPUs) that removes — or newly imposes — the historic blocker. Often paired with a **Goldilocks second act**: both naive extremes fail before the principled middle. Beats: recall the dream + its blocker → new substrate "potentially removing [the] long-standing performance barrier" (StarfishOS) → naive adoption fails at both extremes → structural insight unlocks it.
- UGache: replication "causes cache redundancy," partition "suffers from diminishing marginal utility" → the balance
- PhoenixOS: "retrofits CPU-based concurrent C/R for GPUs through software-based approaches"

**P5. Root-cause detective.** Startling symptom → systematic exoneration of suspects → single *named* culprit → cure by inverting the culprit. IPADS twist: the culprit gets a **sympathetic backstory** (it was rational once), and is always coined as a noun-phrase.
- Sereno: symptom "jank rate… by 153%" while "throughput degrades by only 1.01%"; exoneration "attributable neither to CPU/GPU saturation nor to cache contention, but to…"; culprit "not a design oversight, but a consequence of legacy real-time design principle"
- vBPF: "These problems stem from a fundamental architectural flaw: eBPF's reliance on a static-binding model" (cure: late-binding)
- Culprit noun-phrases: "locality mismatch" (PowerInfer), "strict step-level dependency" (FlowANN), "four types of idleness" (Quark)
- The exoneration sentence ("neither X nor Y, but Z") is the single most recognizable tell of this plot.

**P6. The missing first-class citizen** (SOSP-centric). A capability exists only as scattered point solutions; argue the OS should own it, with an enumerated 3-benefit case, then challenge-per-section structure.
- Copier: "argues the necessity of making copy a first-class OS service (like file systems and network), for three reasons"
- PhoenixOS: "the first OS service that can concurrently checkpoint and restore (C/R) GPU processes—a fundamental capability"

**P7. Embarrassingly simple, rigorously defended.** Enumerate the complex incumbents and their tuning burden; state a one-line idea; spend the paper proving when it can fail and that it rarely does; close with deployment. Rare as a whole-paper plot; common as a *defensive beat* ("Although the idea may appear simple…", KunServe).
- LMetric: "the hyperparameters cancel out during score comparisons among instances, so no tuning is required"; self-audit "We also derive the mathematical conditions under which multiplication may fail… extremely rare in practice"; epilogue "canary release confirms its effectiveness."

**P8. Expedition into the wild** (booming 2025–26, tracks industry co-authorship). Privileged production access yields a characterization with numbered, counter-intuitive takeaways; an artifact built on them; deployment body-count as epilogue. Beats: claim of unique access → numbered takeaways with ≥1 reversal of intuition → production payoff.
- KVCache-in-the-Wild: "contrary to a straightforward observation that multi-turn requests may dominate most reuses, single-turn requests dominate 97% KV$ reuses"
- SDCHunter: "23 SDC-defective GPUs harvested from a large-scale production cluster"; payoff "mitigated 40 SDC incidents"
- Human stakes are allowed here: "engineers often waste weeks debugging phantom code issues, unaware that the root cause is a silent hardware defect."

**Blends and correlations.** Strong papers fuse two plots with a *fusing device*: KunServe fuses P1+P2 by making the indictment ("replace one set of queued requests with another") create the vacuum the unnoticed fact fills; PICKER fuses P2+P3 — the discovery creates a "correctness-performance dilemma" only the window can escape; Sereno fuses P5 with a repurposing twist (the cure is an accelerator turned into a brake). Venue skew: OSDI'26 → P5 + thesis-titles; SOSP → P4/P6 abstraction arguments; EuroSys'26 → P2; FAST/NSDI → P8+P1 trace-driven indictment. Temporal drift: 2023–24 insight-led; 2025–26 production-evidence-led with deployment epilogues.

**Page-one legibility — five markers that declare the plot early:** (1) shape declared in abstract sentence 2–3; (2) title carries the plot type (thesis-title = P1/P7, "Revisiting" = P4, "in the Wild" = P8, metaphor-title encoding the insight = P2); (3) one killer statistic within ~20 lines (239×, 153%, 46% idleness); (4) a coined noun-phrase as the story's McGuffin (lock fission, parameter-centric, Copy-Use window) — everything after is "challenges to realize [the noun]"; (5) for P5, the "neither X nor Y, but Z" exoneration sentence.

---

# PART 2 — The nine-beat tension curve

1. **Prosperity** (1 short ¶): a technology at its zenith, adoption name-drops (Meta/Apple/Microsoft). Tension near zero.
2. **Betrayal with a number** ("However…"): first pain metric, always concrete (239×, 153%, 31×, >1s of cold start against 50–100ms of useful work).
3. **Escalation**: blast radius widens metric → users → industry ("Microsoft reports that over 3.9% of GPU users experience quality issues from migration stalls caused by C/R"; "compel smartphone manufacturers to make compromises"), with "Worse still" stacking secondary damage on an already-fatal wound (KunServe uses two literal "Worse still" beats).
4. **Failed-suitors ladder**: each prior approach gets one paragraph and **dies by a number on the paper's own metric**; the paragraph's last sentence is the execution verdict ("resulting in high inference latency."; "clearly impractical."). Kill the *idealized* version: "even deeply compressed models remain too large… approximately 40GB" (PowerInfer); "achieving a 100% cache hit… clearly impractical" (BlitzScale).
5. **Villain unmasking**: a *structural* cause — never a rival system; rivals are portrayed as fellow victims. Villain types: a design decision (static-binding), a mismatch (locality mismatch), an era's assumption ("legacy real-time design principle"), or the field's methodology (AFaaS: "simplified assumptions").
6. **Dark moment**: the requirement is made to sound impossible exactly one paragraph before the turn — via triple-lack (Sereno's three consecutive "lack of…"s), a two-horned quantified dilemma (PICKER: correctness vs "reducing their applicability by around 90%"), a pincer (static analysis "cannot access", dynamic "comes too late"), or arithmetic impossibility (BlitzScale: "requires 576 Gbps per-GPU… far exceeding the available bandwidth").
7. **The Turn** ("Fortunately, / Our key insight / We observe"): the insight is always an **observed, measured fact**, not a clever idea — "over 80%" of activations, "nearly 80% of instances", "76%" self-contained, "up to 7.4% of total bandwidth" idle, "R≈0.86". Frequently an inversion (accelerator→brake; GPU opacity→API-level visibility) or a scavenge (idle cores, idle fabric, replicated parameters — treasure in plain sight).
8. **Humility re-tension**: "Although the idea may appear simple… challenges" — three challenges (exactly three in 8/10 mapped intros; occasionally two), each paragraph ending with counter-move + §-promissory note; challenges mirror the dark moment's lacks or the suitors' failure axes (vBPF's three suitors' failure axes become exactly its three mechanisms).
9. **Release in the wound's own currency**: results answer the beat-2 pain number in the *same unit and scale* — 239× spike ↔ "12.7-72.2× tail latency reduction"; "hundreds of milliseconds to several seconds" ↔ "5.45 ms and 9.41 ms"; 6.2s stall ↔ "622 milliseconds". Plus trust tokens: LoC, "running reliably in production for over 18 months", price theater ("$2,000… only 18% slower… $20,000"), open-source URL.

**Variants.** *Two-wave* (BlitzScale, PICKER, PhoenixOS): first insight solves half; a fresh cliff is manufactured mid-intro so a second insight gets its own despair→turn cycle. *Discovery-led* (PICKER, Sereno): the authors' own measurement is the inciting incident — tension created, not inherited. *Production-indictment* (AFaaS): the suitors were already deployed and still failed; the turn is distributed across Gap→technique pairs, no single "Fortunately". *Catechism* (PhoenixOS, DGC): bold run-in headers / literal questions stage each beat ("Can we achieve…?"; "How to achieve correct and efficient remote marking?").

**Pacing fingerprint.** Openings sprint (2–4-sentence ¶s); the intro slows to its *longest* paragraphs at the challenges (post-insight), where trust is won; it snaps at three points: suitor-execution verdicts, pivot question one-liners, and the imperative before the turn ("it is imperative to enable LLM inference to dynamically yield memory bandwidth").

**Three reproducible rules.**
1. **Kill each suitor with a number on your metric, and order the ladder so the last corpse holds your ingredient.** KunServe's migrate already works cluster-wide (→ cluster-wide replication insight); PowerInfer's DejaVu already exploits sparsity (→ the power-law dissolves its exact flaw); or build a pincer whose gap *is* the insight (PICKER).
2. **Unmask a structural villain, then make the requirement sound impossible exactly one paragraph before "Fortunately."** Name a design decision / mismatch / era's assumption as "the root cause" — never a rival system.
3. **Make the insight a measured fact, immediately re-tension with §-stamped challenges, and cash out in the wound's own currency.**

---

# PART 3 — Threading the story beyond the intro

**§2/§3 re-tells the intro as a case being built. The trick: the intro asserts, the motivation section *measures*.** Every bare §1 claim reappears in §2/§3 upgraded with a number, figure, or named tag that did not exist before: PowerInfer's "hindered by the slow PCIe interconnect" becomes "Over 99.5% of processing time is consumed by transferring LLM weights"; FissLock's one-line complaints become "Issue#1: Unstable latency / Issue#2: Limited acceleration / Issue#3: Workload sensitivity" with fresh testbed data. Anti-repetition techniques: (a) claim→measurement escalation; (b) *naming in §2 what was anonymous in §1* (Issue#N, Observation N, ❶–❹, R0–R2); (c) turning the intro's related-work critique into an in-paper experiment with a figure; (d) elimination-of-remedies structure closing with a recap-bridge ("The above analysis indicates that the memory pressure in EBS cannot be resolved by…", RASK).

**Design sections read as a quest** — subsection openers re-invoke the danger before presenting the mechanism (8/8 papers): "If we randomly place neurons on GPU and CPU, the GPU cannot fully utilize its powerful computation capability…" (PowerInfer §6); or re-pose the challenge as a question mid-design: "Instead, we ask: given a fixed reclamation budget, which ranges should we reclaim first…?" (jwmalloc §3.3); or let the paper's own first attempt **fail on stage**: "the strawman solution takes up to 50 ms…, which exceeds the microsecond-scale launch-time window by four orders of magnitude" (PICKER §6, with forward citation to §7.3 as proof). Variant: the *progress recap opener* ("We have achieved efficient range writes with the log-structured leaf (§4.1). In this section…", RASK §5).

**Continuity devices, ranked by frequency:**
1. **Named tags reused across ≥3 sections (8/8)** — Insight-1/2, Issue#1–3, ❶–❹, R0–R2 + O1–O3, Observations 1–5 + Principles 1–3, Challenge-1/2.
2. **Design-section names repeat the challenge-section names (6/8)** — UGache: §3.1 "Cache Policy"/§3.2 "Extraction Mechanism" (challenges) become §6/§5 (solutions), with §4 stating the mapping.
3. **Title words echoed in section names (6/8)** — PICKER's title "Accurate and Ultra-Fast Launch-Time Validation" → §5 "Accurate Launch-Time Validation" + §6 "Ultra-Fast Launch-Time Validation" (the title is literally the table of contents); HongMeng "Microkernel Goes General" → "The Case for a General Microkernel" / "Revisiting Microkernel for Going General" / "HongMeng in the Wild".
4. **Insight sentence restated near-verbatim intro→design (4/8)**.
5. **Forward-promises redeemed with explicit back-references (5/8)** — "as analyzed in §2.2" justifying the eval's baseline set (PowerInfer).
6. **Design citing forward into the eval (2/8)** — "Our experimental results (see §7.3) show that the strawman solution takes up to 50 ms" (PICKER).
7. **The hero foreshadowed inside motivation figures (2/8)** — a "UGache" / "RASK (our design)" line plotted among the rivals *before* the system is described.
8. **Verdict boxes ending each design subsection (1/8, strongest single device)** — HongMeng's one-line "Decision: Not all OS services require the same class of isolation." and the "Retained:/Flexibilized:/Enhanced:" verb lines.
9. **Observation→Optimization→Potential-benefit triads (1/8)** — RASK §3.1/§3.2, each triad pre-quantifying an eval result ("reduces LBAIndex write counts by 58.4–77.0%").

**The eval is a trial of the intro's promises** — all 8 evals redeem the intro's headline numbers verbatim, with question lists mirroring the claims. Worked chain (PICKER): promise §1 ("reduced the checkpoint cost… from over 115% to under 4%… 84.2% reduction in preemption latency") → question §7.4 ("We study three typical cases… (see §2.1)") → verdict ("the overhead drops to under 4%"; "reducing the average latency by 84.2% to 10.2 µs").

**Eval question lists, measured 2026-09-16 over the 80 English corpus texts (`fulltext/`, ligatures normalized):** 17 of 80 evaluations open with an explicit question list; 1 opens with a roadmap paragraph instead (RhymeRL: "Experiments. First, we compare … Then, we break down …"); the rest go straight to setup. Question counts: 3 questions in 7 papers (SQLDriller, LiqSD, PRISM, PipeLLM, SAVE, SDCHunter, WeBridge), 4 in 7 (Sereno, LLMFolder, RMMAP, StarfishOS, TreeSLS, RefFS, li-sosp24), 5 in 2 (AFaaS, DGC), 6 in 1 (Copier). Median 4, never above 6. 8 of 17 attach a §-ref to every question (TreeSLS, StarfishOS, RMMAP, RefFS, li-sosp24, AFaaS, Copier, DGC). Labels: plain bullets 10, Q1/Q2 4, numbered 2, ❶–❹ 1 (Sereno, each glyph carries a category label: "❶ End-to-End Effectiveness … ❷ Mechanism Analysis … ❸ Ablation Study … ❹ System Analysis"). Order is stable: the first question is the end-to-end comparison against baselines in 16 of 17; then per-technique contribution or ablation; then scaling or sensitivity; then overhead or cost; a production or generality question closes when present (AFaaS Q5 "How is the performance of the production system after deploying AFaaS? (§6.6)", li-sosp24 Q4 "In production environments, does VPRI effectively minimize the impact on SLOs …? (§7.4)"). DGC adds a one-sentence answer preview right after the list ("The results show that, at an equal CPU budget, DGC raises critical-jOPS by 24% over Shenandoah and cuts tail latency by 64% …"). Rule: 3–5 questions, first one end-to-end in the wound's currency, each with a §-ref, optionally a category label per question and a one-sentence answer preview.

**The epilogue has three modes** (~evenly split): *pure echo* (headline number restated, 3–4 sentences); *sequel hook* — always the paper's **coined noun walking into a new setting** ("The concept of lock fission… could be applied to other contexts… such as disaggregated memory"); *confession* (TreeSLS §8 leads with Limitations; HongMeng's "Lessons" in aphorism form: "Compatible first, then nativize gradually").

**The model thread — jwmalloc's ❶–❹ loop** (the most complete in the corpus): intro coins four glyphs in one sentence → contribution bullets bind mechanism+tag+section → §2.3 proves each tag with field data under glyph-headers ("❹ High Oversubscription… up to 742 threads… on an 8-core device") → §3.x cites the tag at the moment of resolution → **the eval stamps each verdict with the same glyph** ("jwmalloc ensures low-latency memory operations even under heavy oversubscription (❹)") → conclusion opens the sequel with the coined structure ("extend its core principles, such as the closed sibling tree, to server environments"). Stable in form, touched in every section type, closed in the eval.

**Transferable recipe:** coin ≤4 short tags in the intro's problem sentence; re-derive each with fresh data in §2/§3 (upgrade assertion→measurement, never reuse wording); open every design subsection by re-invoking its tag or re-posing it as a question; name design sections after challenge sections; put the title's adjectives into two section names; open the eval with a question list mirroring the intro's claims and stamp each verdict with the tag and the intro's exact number; end with a confession or a sequel for the coined noun.

---

# PART 4 — Openings and closings

**Intro first-sentence taxonomy (25 sampled):** trend declaration 9 ("Post-training with reinforcement learning (RL) has emerged as a new paradigm…"); **bedrock declaration** 7 ("Distributed lock services are essential building blocks…" — old foundation about to crack); definition hook 4 (the defined promise is later broken: "Idempotent GPU kernels **promise** to produce the same output…" — emphasis added); historical anchor 1 (TreeSLS names the convention, then breaks it); shipping-product name-drop 1 (RASK); actor-goal 1 (Quark: "Cloud providers strive to maximize resource utilization while strictly adhering to users' SLOs."); direct scope declaration 1 (LMetric); question run-in 1 (PhoenixOS). **Provocation/epigraph hooks: zero in intro position — provocation lives in titles and abstracts.** Hard statistics are almost never the first sentence: they are the **second beat**, landing after a hook the reader already accepts.

**Hook ↔ plot correlation:** trend hooks feed "rising demand crushes scarce resource" arcs; bedrock hooks feed "old foundation cracks under new workload"; definition hooks feed reconceptualization (the promise breaks); the actor-goal hook belongs to operational-experience papers.

**Abstract vs. intro divergence rule:** the stronger the contrarian claim, the more the two hooks differ — the abstract fires the twist in sentence 1 ("We discovered that a GPU kernel can have both idempotent and non-idempotent instances…", PICKER; "Distributed filesystem metadata updates are typically synchronous." — five words, then the reversal, SwitchFS), while the intro re-derives it from shared ground. Me-too trend papers mirror the same sentence twice.

**Closing moves (conclusions):** quantified recap as final sentence (9/25); deployment fact (4: "saving more than 100,000 CPU cores"); vision sentence (6 — clustered in OS-vendor collaboration papers: "We anticipate that the design of Spars will play a pivotal role…"); sequel tease / limits (5: "We leave the investigation of these to future work"); **unquantified "evaluation confirms" recap — the weak closer** (4: "Our evaluation confirms the advantage and efficacy of UGache."). **The open-source URL is an intro-closer (12/25), never a conclusion move (0/25).** Flagship closers stack deployment + limits + generalization on numbers; weak closers are swappable boilerplate. Covert narrative in acknowledgments: revision history ("the reviewers from SOSP'24, OSDI'24 and SOSP'25") and even title provenance (LMetric credits a reviewer "for suggesting the classic system term 'simple is better'").

**Section titles do narrative work:** verdict headings ("Load-balancing Alone is Insufficient…"; "Simple Multiplication May Be All You Need"); conflict headings ("KV$-awareness vs. Load balancing: The Trade-off"); exposé ("Demystifying the Reality of Cloud Utilization"); advocacy ("The Case for a General Microkernel"); objection-preemption ("Why not overprovisioning?"; "Why not choose user-level or hypervisor-level SSI?"); confession ("5.2 Strawman" followed by a design ladder that deletes one term of the latency formula per subsection, PICKER §6.1–6.3); trial-of-suspects sequences ("The Case of Linear Combination / …Filter-based / …Simulation-based", LMetric); detective ladders ("Physical Attribution: Bandwidth → Architectural Root Cause Analysis → Repurposing Speculative Decoding", Sereno).

---

# PART 5 — ANTI-STORIES (narrative anti-patterns)

What separates the strong papers from the weak ones in this same corpus:

1. **ANTI: swappable openings.** A bedrock first sentence that could open five other papers ("X is a critical component of modern data centers") with no workload-specific stake in sight. Strong papers make the hook load-bearing for *their* plot.
2. **ANTI: the unquantified "evaluation confirms" closer.** "Our evaluation confirms the advantage and efficacy of X." — open and close could be swapped between papers. Close on a number, a deployment fact, limits, or the coined noun's sequel.
3. **ANTI: release in the wrong currency.** Pain established as a 239× latency spike but results reported as throughput or GPU-hours. The results sentence must answer the beat-2 number in the same unit and scale.
4. **ANTI: a rival system as the villain.** Attacking vLLM/Linux/CephFS by name makes reviewers defensive and dates the paper. The villain is structural (a design decision, a mismatch, an era's assumption); rivals are its victims.
5. **ANTI: insight-as-idea.** "Our key insight is that we can combine A and B" — that's a design choice, not an insight. The turn must carry a measured fact proving the escape hatch exists in the world ("over 80%", "R≈0.86", "7.4% idle").
6. **ANTI: challenges before the insight.** Enumerating difficulties before the reveal casts doubt on the whole enterprise; after the reveal, the same list reads as an execution plan.
7. **ANTI: the intro replayed verbatim in §2.** Motivation must *upgrade* each intro assertion to a measurement with a new tag — same wording twice is wasted pages.
8. **ANTI: dropped threads.** Tags coined in the intro (C1/❶/Gap-2) that never reappear in design or eval; §-promises never redeemed with a back-reference. Every coined tag must be closed — ideally stamped on an eval verdict (jwmalloc).
9. **ANTI: turn without a dark moment.** "Fortunately" arriving before the despair is established wastes the insight; make the requirement sound impossible exactly one paragraph earlier (triple-lack, quantified dilemma, pincer, or arithmetic cliff).
10. **ANTI: unearned vision-sentence endings** *(inference from closer distribution, not an observed failure)*. In this corpus, "We anticipate X will significantly influence…" closers appear almost exclusively in shipped/OS-vendor-collaboration papers; without that footing, prefer numbers, limits, or the sequel.
11. **ANTI: statistic as the first sentence.** The killer number lands as the *second* beat, after a hook the reader already believes; leading with it buries the frame.
12. **ANTI: plot soup.** Blending two master plots without a fusing device (the indictment must create the vacuum the unnoticed fact fills — KunServe). Two half-told plots read as an unfocused paper.
13. **ANTI: stakes without a bar.** Quoting pain numbers with no requirement to violate (a less-than-1-second SLO, the 50–100ms useful-work budget, frame deadlines). Set the bar first; the number becomes a violation, not trivia.

---

14. **ANTI: a capability statistic in the prosperity beat** *(author's correction, 2026-09-12)*. Of 72 corpus first paragraphs, 11 carry a number and every one of them is a stake, a scale, or a pain figure (bursts "surge to 50× the average", "AI jobs now consume more than 10% of cloud storage bandwidth", "metadata operations account for 67%–96% of all filesystem requests", "a 500 ms increase in latency can lead to a 20% decrease in overall traffic"). None is a success rate or accuracy of the technology being served. Prosperity is carried by adoption name-drops (products, companies, "thousands of desktops"), never by a benchmark score; the first number the reader meets is the pain number in beat 2.

# PART 6 — Story-review checklist

- [ ] Which master plot (P1–P8)? Is it declared by abstract sentence 2–3 and legible from the title?
- [ ] One coined McGuffin noun on page 1 that the whole paper "realizes"
- [ ] Beat 2 pain number within 150 words; a bar/SLO stated before it
- [ ] Suitors each die by a number on your metric; last corpse holds your ingredient
- [ ] Structural villain named as a noun-phrase (with sympathetic backstory if P5)
- [ ] Dark moment one paragraph before the turn; turn carries a measured fact
- [ ] Challenges after the insight, each ending in a §-promise
- [ ] Results answer beat 2 in the same unit; URL at end of intro, not conclusion
- [ ] §2 upgrades every intro assertion to a measurement with a new tag
- [ ] Design subsections re-invoke their tag/question; title words appear in ≥2 section names
- [ ] Eval question list mirrors intro claims; verdicts stamped with tags + exact intro numbers
- [ ] Epilogue: echo with numbers, confession, or sequel for the coined noun — never unquantified boilerplate

---

*Built 2026-09-02 from four workflow lenses over the corpus in `files/`. Companion: `DOs-and-ANTI-IPADS.md` (mechanics). Full lens reports live in the session workflow transcript.*
