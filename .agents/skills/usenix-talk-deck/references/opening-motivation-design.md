# Opening, motivation, insight, and design walkthrough

A USENIX systems talk opens with a one-screen title (median 29 words, logos below, presenter in bold), goes straight to content on page 2 in 113/120 decks, and spends its first three or four slides establishing that a domain matters and then hurting the audience with a measured number ("6.1 billion", "Over 70% time is spent on rollout!", "384 A100 GPU, 3.5 months"). It then names what exists and why it is not enough (74/120 decks use "existing / prior / strawman / state-of-the-art" language, 25/120 with check-and-cross tables), pauses on a labeled Insight or Key Idea slide a little more than a third of the way in (64/120 decks, median position 0.38 of the deck), lists two or three Challenges (72/120 decks), shows one architecture picture, and then zooms into one mechanism per slide, often dragging a single worked example through them, until evaluation begins around 72% of the way through. Everything below is a rule extracted from that arc, with the deck and PDF page that shows it.

Corpus note: the per-deck reader profiles were not delivered for this chapter (0 decks), so every "N/120" below is either quoted from stats.md or a count I ran over the extracted page text and page metadata of all 120 decks; visual claims come from a 27-deck sample of rendered title pages and about 70 rendered content pages I viewed.

## A. Title slide anatomy

1. **The title slide is one screen: title, authors, affiliations, logos, nothing else.** Median 29 words; anything over ~50 words is the top decile.
   *Evidence:* stats.md §8 title-slide words: p10 19, p25 22, median 29.0, p75 37, p90 51. 113/120 title pages contain at least one raster image (94/120 contain two or more); the 7 image-free title pages are Beamer/Typst decks or pure-text designs.
   *Exemplars:* `osdi25_slides_shen_weihang p.1` title, five names, one affiliation, two logos; `nsdi26_slides-guo-zerui p.1` title, three names, lab name, one logo; `nsdi26_slides-kataria p.1` title, subtitle, names, three logos.
   *Apply:* budget 25-35 words and one row of logos at the bottom.

2. **Mark the presenter typographically; bold is the majority, underline the minority.**
   *Evidence:* In my 27-page visual sample, 20/27 title slides visibly single out the speaker: 15 by bold (some also with a photo), 5 by underline; 2 more put the speaker alone on a line ("Joint work with ..."); 5 leave all names equal. Only 3/120 decks use the words "Presented by" or "Presenter" in title text.
   *Exemplars:* `osdi25_slides_huang_yibo p.1` bold first author; `osdi25_slides_shen_weihang p.1` underlined first author; `nsdi26_slides-hosseini p.1` "Presented by" line for a non-author presenter; `osdi25_slides_zhu_jinhao p.1` speaker alone, "Joint work with ..." below.
   *Apply:* bold the speaker; if a non-author presents, add a "Presented by" line.

3. **Affiliation appears as logos more often than as text.**
   *Evidence:* 64/120 title pages spell an institution in text; 23/27 sampled title pages show institution logos (2-4 typical, 7 in the extreme case). Author photos are rare (3/27).
   *Exemplars:* `nsdi26_slides-mishra p.1` seven logos in one row; `nsdi26_slides-agarwal-anup p.1` three author photos plus two logos and an email; `nsdi26_slides-wang-zirui p.1` five author photos.
   *Apply:* logos in a single bottom row, same height, greyscale if they clash.

4. **Artifact badges go top-right, as the official USENIX images, and are a minority signal.**
   *Evidence:* Text regexes find only 2/120 (stats.md title_has_badge_text 2/120, artifact_badge 1/120) because most badges are images: 6/27 sampled title pages carry them (4 as the three USENIX "Available / Functional / Reproduced" images, 2 as text).
   *Exemplars:* `osdi25_slides_huang_yibo p.1` three badges top-right; `nsdi26_slides-xiang-iceberg p.1` three badges top-right, NSDI'26 bottom-right; `nsdi26_slides-lu-runwei p.1` text line "Artifact Evaluated: Available · Functional · Reproduced"; `osdi25_slides_leblanc_hayley p.1` "Distinguished Artifact Award" line.
   *Apply:* if you have badges, use the official PNGs at ~8% slide height, top-right, and do not mention them in speech.

5. **Conference name, date, and venue are optional and used by about a quarter.**
   *Evidence:* 22/120 title pages name NSDI/OSDI/USENIX in text; with logos included, 12/27 sampled pages show the conference. Date strings appear on 19/120, city on 7/120, an email on 3/120, a URL on 5/120 (stats.md title_has_url 4/120), and an equal-contribution marker on 7/120. Split: 12/27 show the venue, 15/27 do not; recommendation is to include a small "NSDI '26" chip because the PDF outlives the session.
   *Exemplars:* `nsdi26_slides-lu-runwei p.1` "NSDI '26" chip top-right; `nsdi26_slides-krentsel p.1` nsdi'26 logo top-left; `osdi25_slides_giortamis_emmanouil p.1` "USENIX OSDI 2025, Boston, USA" footer line.

6. **Dark title cards are a stylistic minority.**
   *Evidence:* 4/27 sampled title pages are dark; stats.md §6 puts dark-background decks at 8/120 (7%).
   *Exemplars:* `nsdi26_slides-zhou-starfish p.1` dark with topology art; `nsdi26_slides-bhardwaj p.1` maroon full-bleed; `nsdi26_slides-heo p.1` dark with gradient.

## B. The hook

7. **Page 2 is content, not an outline.**
   *Evidence:* 113/120 decks put the first content slide on p.2 (5 on p.3, 2 on p.4). Only 6/120 make p.2 an Outline/Agenda; stats.md outline_agenda is 16/120 (13%), and 9 of those re-show the outline as section dividers.
   *Exemplars:* `osdi25_slides_shen_weihang p.2` "XPUs are Widely Adopted"; `nsdi26_slides-zhou-titrate p.2` "6.1 billion"; `nsdi26_slides-shawger p.2` "Table of Contents" (the minority pattern).
   *Apply:* skip the outline; if your deck is long, use one-line section dividers instead.

8. **Most decks open on a domain-importance slide, not on the pain.**
   *Evidence:* My classification of the 120 first-content headlines: 69 background/importance/trend ("X is everywhere / critical / widely adopted"), 19 pain or gap stated in the headline, 11 generic labels ("Motivation", "Background", "Challenge", TOC), 9 questions, 4 anecdote/prop/bare-number, 4 contribution-first, 4 image-only.
   *Exemplars (importance):* `osdi25_slides_mohoney_jason p.2` "Vector Search is Everywhere"; `osdi25_slides_zhu_jinhao p.3` "Semantic Search Is Everywhere"; `nsdi26_slides-cho p.3` "Bluetooth devices are ubiquitous"; `osdi25_slides_shen_weihang p.2` "XPUs are Widely Adopted"; `nsdi26_slides-scazzariello p.2` "Network Functions Are Pervasive".
   *Exemplars (pain-first):* `nsdi26_slides-agarwal-anup p.2` "All past congestion control algorithms (CCAs) starve flows"; `osdi25_slides_jiang_yuxuan p.2` "Healthy Metrics, Broken Training"; `nsdi26_slides-wang-zirui p.2` "Model hub storage is growing unsustainably"; `nsdi26_slides-li-zhenyu p.2` "Failures are inevitable in cloud systems"; `osdi25_slides_huang_yibo p.2` "Scaling Out a Transactional Database is Hard..."; `nsdi26_slides-gu p.2` "Faulty operations cause production failures".

9. **The hook slide is sparse and visual.**
   *Evidence:* First content slides have median 26 words (p25 13, p75 49); 48/120 have 20 words or fewer; 91/120 carry a raster image (logos of products, a screenshot, a chart).
   *Exemplars:* `nsdi26_slides-sabanic p.2` one sentence plus three cloud logos; `nsdi26_slides-kataria p.2` a submarine-cable world map and no words; `nsdi26_slides-karanika p.2` a headline alone ("A Routine Users Want: Is It Safe?") that builds over later pages; `nsdi26_slides-zhu-jingyuan p.2` "Planning my trip to Seattle ..." over a Wikipedia screenshot.
   *Apply:* one sentence headline, one picture, at most one citation footnote.

10. **The pain number arrives by slide 3 or 4.**
   *Evidence:* Scanning extracted text for the first quantitative claim (percent, multiplier, unit, or dollar figure, ignoring page numbers): 23/120 decks have it on p.2, 46/120 by p.3, 65/120 by p.5; the median first number is on logical slide 4; 116/120 have one somewhere. This undercounts decks whose numbers live in images (e.g., `nsdi26_slides-cao p.2` shows outage headlines as screenshots).
   *Exemplars:* `nsdi26_slides-zhou-titrate p.2` "6.1 billion / The number of packets dropped across the Internet in the past minute"; `nsdi26_slides-chaudhry p.4` SSD price chart with "~4x" arrow; `osdi25_slides_jiang_yuxuan p.2` "BLOOM (176B) - 384 A100 GPU, 3.5 months ... Took 10 days to notice, 4 more to diagnose and fix".
   *Apply:* if slide 2 is the domain, slide 3 must carry the number.

11. **The pain-number idiom: one bold figure, its unit, and the consequence in the same sentence.**
   *Evidence:* Verbatim: "Over 70% time is spent on rollout! Even worse on agentic tasks." (`nsdi26_slides-wu-yongji p.4`); "0.28PB" to ">77PB" on a log chart (`nsdi26_slides-wang-zirui p.2`); "E.g., BBR, deployed at Google (40% Internet traffic)" (`nsdi26_slides-agarwal-anup p.2`); "More than 50% of cloud customers use serverless functions" (`nsdi26_slides-sabanic p.2`); "Memory is expensive (~50% of CapEx) but underutilized due to stranding" (`nsdi26_slides-zhong p.2`); "Hugging Face hosts 2M+ models / Top 0.01% models get ~50% downloads" (`nsdi26_slides-lou p.4`); "Extreme cold-start latency (up to 45s)" (`nsdi26_slides-lou p.9`); "20% increase ⟶ 1.7X p99 latency" (`nsdi26_slides-saxena p.3`); "300 billion files, 1 billion directories / ~300KB average file size" (`nsdi26_slides-xu p.2`); "3 months · 6,000 GPUs" (`nsdi26_slides-cui p.4`); "Root Causes (100K GPUs, 9 months)" (`nsdi26_slides-guan-yu p.2`); "Over 1/3rd root-caused to incorrect inputs" (`nsdi26_slides-krentsel p.3`); "At least 45% of all enterprise IT workloads are run in small-scale data centers" as a quoted survey line (`nsdi26_slides-zhou-starfish p.3`).
   *Apply:* color the number, keep the source as a footnote, and say the consequence aloud.

12. **A pivot question closes the motivation and opens the design.**
   *Evidence:* 52/120 decks have at least one headline that is a question beginning with can/how/why/what/should; stats.md counts question headlines in 64/120 decks (53%) though only 4.9% of all headlines are questions, so each deck uses one or two. The question typically sits between the pain and the insight.
   *Exemplars:* `nsdi26_slides-wu-yongji p.5` "How to speedup rollout while minimizing the cost?" alone on a black slide; `nsdi26_slides-zhang-zhaochen p.15` "Can a readily deployable CC achieve O(1)-step convergence?" overlaid on the dimmed prior-work table; `nsdi26_slides-scazzariello p.15` "Can we design a system that is power-efficient, easy-to-deploy, and supports advanced network functions?"; `nsdi26_slides-krentsel p.10` "So, just check your inputs?"; `nsdi26_slides-sabanic p.12` "Can we use confidential virtual machines (CVMs)?"; `osdi25_slides_huang_yibo p.8` "How to Scale Out a Database on a CXL Pod?".
   *Apply:* write the question so that the three adjectives in it become the columns of your comparison table (rule 14).

## C. Problem statement and "existing approaches fail because"

13. **Name what exists, then say in one clause why it is not enough.**
   *Evidence:* 74/120 decks use "existing / prior / strawman / state-of-the-art / naive / fall short" language on a non-title page; 48/120 put it in a headline. Headline forms, verbatim: "Existing Solutions are not GENERAL" (`osdi25_slides_shen_weihang p.11`, with three red-X reasons "#1 Not Portable, #2 Not Evolvable, #3 Not Uniform"); "Existing solutions do not close this gap" (`nsdi26_slides-cho p.6`); "Why existing solutions fall short?" (`nsdi26_slides-lu-jun p.5`); "Limitations of Existing Memory Management Approaches" (`nsdi26_slides-wang-zixuan p.6`); "Limitation of Existing Architectures" (`nsdi26_slides-wu-yongji p.12`); "Existing work does not tackle this challenge" (`nsdi26_slides-zhou-titrate p.18`); "Why Current Solutions Fail?" (`nsdi26_slides-shen-yixin p.12`); "Existing TE: Terrible Trade-off" (`nsdi26_slides-mao p.4`); "Existing Solutions Fall Shorts" (`osdi25_slides_wang_yun p.6`).
   *Apply:* one headline slide per family of prior approach, never a "Related Work" bibliography (stats.md related_work flag: 1/120).

14. **The "none achieves all three" table is the canonical move.**
   *Evidence:* 9/120 decks headline it ("None of the existing approaches solve all three", "No Current System Provides all Three", "Existing work fails to achieve the three simultaneously"); 25/120 decks use check/cross glyphs somewhere, 16 of them on an existing-approaches slide. The table has 3 desiderata columns, 3-4 prior rows, and your system as the last row with all checks.
   *Exemplars:* `nsdi26_slides-hosseini p.5` yes/no table, CacheCatalyst last row all "yes"; `nsdi26_slides-zhou_yajie p.12` "Goal: Balance Tradeoffs of 3 Pain Points" check/cross grid with a "?" cell; `nsdi26_slides-rossman p.27` triangle of three properties; `nsdi26_slides-zhou-starfish p.15` radar chart, three axes; `nsdi26_slides-guan-yu p.3` two columns "WIDE coverage but SHALLOW visibility" with green checks and red crosses; `nsdi26_slides-xygkou p.14` "LIM.1 Shrinking, LIM.2 Blacklisting, LIM.3 IPv6 IBR locality" against one green check.
   *Apply:* pick exactly three properties, the same three you will re-use as goals (rule 22) and as evaluation sections.

15. **Strawmen are numbered and each gets a slide with a chart or a cons list.**
   *Evidence:* 4/120 decks headline "Strawman"; more use "Naive" or "Option 1/2" inline.
   *Exemplars:* `nsdi26_slides-agarwal-anup p.15` "Strawman 1: Filter noise (min/mean/low-pass...) / Hard to fully eliminate all noise" with a jitter trace, then `p.17` "Strawman 2: Change the coordination function"; `osdi25_slides_zhang_dingyan p.9` "Strawman solution#1: Caching ... Cons#1 limited capacity" and `p.10` "Strawman solution#2: Local-SSD loading ... Cons#1: a magnitude lower bandwidth than network"; `nsdi26_slides-yu p.10` "Strawman Solution: Naive Pipeline"; `nsdi26_slides-zhou-titrate p.18` four "Can we ...?" options each answered with a red X ("Can we pick a static threshold? / Different queues have different ideals").
   *Apply:* two strawmen maximum; the second should be the obvious fix of the first.

16. **Baselines are named with venue tags on the motivation slide, not only in evaluation.**
   *Evidence:* stats.md related_work flag is 1/120, so prior systems are cited inline on problem slides rather than on a dedicated slide; 74/120 decks carry existing-approach language somewhere.
   *Exemplars:* `osdi25_slides_shen_weihang p.12` "Existing Solutions, e.g., Effisha [PPoPP'17], FLEP [ASPLOS'17], REEF [OSDI'22], ..."; `nsdi26_slides-wang-zixuan p.6` "Static-MR e.g., Fastswap (Eurosys'20)" as a card with Technique / Pros / Cons; `osdi25_slides_mohoney_jason p.13` "Faiss-IVF" vs "SCANN" latency-and-recall chart under "Challenge: Handling Updates"; `nsdi26_slides-wu-yongji p.12` "Colocated Architecture (veRL)" vs "Decoupled Architecture (OpenRLHF, ...)".
   *Apply:* the systems you cross out here must reappear as bars in the evaluation.

17. **Measurement-study decks replace strawmen with a numbered Observation series.**
   *Evidence:* 6/120 decks run two or more "Observation N" headlines before the design; the observations become design principles.
   *Exemplars:* `nsdi26_slides-wang-chendong p.6` "Observation #1: Network RTT ≪ Storage RTT ... Network delay: 4.8%", `p.7` "Observation #2: Pairwise and Asymmetry", `p.8` "Observation #3: Backward-Propagated Queueing", then `p.9` "Design Principles from NVMe-oF Characteristics"; `osdi25_slides_chai_xiaohu p.8-10` "Observation-1: Insufficient for End-to-End Latency", "-2: High tail latency under concurrent", "-3: Performance degrades in sustained execution", then `p.11` "Gaps from Industry Perspective"; `nsdi26_slides-shen-yixin p.5` "Observation #1: The Inevitable Tradeoff".

## D. The insight / key idea / opportunity slide

18. **About half the decks have an explicitly labeled insight slide; put it just past one-third.**
   *Evidence:* stats.md insight flag: 63/120 (52%). My count: 44/120 have "Insight / Key Idea / Core Idea / Opportunity / Observation" in a headline, 49/120 have such a label at the start of a body line, 64/120 have either. The first such slide sits at median 0.38 of the PDF (p25 0.27, p75 0.48). Split: 64 with, 56 without; decks without one still have an "Approach:" or "Our Solution:" slide, so the recommendation is to label it, because the label is what the audience writes down.
   *Exemplars:* `nsdi26_slides-agarwal-anup p.18` (page 18 of 32); `nsdi26_slides-wu-yongji p.9` (9 of 25); `osdi25_slides_shen_weihang p.14` "Opportunity: XPU Programming Paradigm" (14 of 36).

19. **The insight is one sentence with a mechanism-shaped verb, and it is usually paired with the idea it enables.**
   *Evidence:* Verbatim insight sentences: "Key Insight: Split fair-share: capacity & flow count / Encode less information ⇒ bound impact of noise" (`nsdi26_slides-agarwal-anup p.18`); "Insight: Most Workers Behave Similarly / Differences Reveal Problems" (`nsdi26_slides-guan-yu p.7`, over a 16-worker ring diagram); "Insight: Rollout Can Exploit Preemptible Resources ... Up to 90% cheaper! / Match hardware to workload characteristics" (`nsdi26_slides-wu-yongji p.9`); "Insight: Low-latency communication is typically needed only at modest scale (e.g., ≤12 servers)" (`nsdi26_slides-zhong p.14`); "Key Insight: Each node can predict its current sync error bound based pre-profiled drift and hop errors bounds. / Key Idea: Each node only synchronizes with neighbors whose predicted error bound is lower than its own." (`nsdi26_slides-lei-syncwise p.23`); "Retrofit RNIC offloading to perform MW binding/unbinding operations remotely → fine-grained remote memory allocation/deallocation without any MN CPU involvement" (`nsdi26_slides-wang-zixuan p.11`); "Insight: DB internal state modifications can be reconstructed or discarded upon recovery - logging not needed" (`osdi25_slides_huang_yibo p.13`); "An XPU task can be abstracted as a sequence of commands executed on a command queue" (`osdi25_slides_shen_weihang p.15`); "Key insight: Leverage Rust types for a precise approximation" (`osdi25_slides_adam_justus p.38`); "Core Idea: A Queue-Based Packet Storage / Exploit the switch shared buffer to store payloads" (`nsdi26_slides-scazzariello p.16`); "Insight: observe multiple indicators of ground truth" (`nsdi26_slides-krentsel p.11`).
   *Apply:* write the insight as "X is true, therefore we can Y"; the "therefore" half becomes the key idea.

20. **Three rhetorical shapes recur: the question-and-answer card, the borrowed-analogy, and the "why not?" nudge.**
   *Evidence:* 49/120 decks label an insight at the start of a body line; the three shapes below are the ones that recur among the 32 insight slides whose full text I read.
   *Exemplars:* `nsdi26_slides-hosseini p.8` "If most resources have not changed, why does browser keep asking? / Validate everything once, at the start of the page load." (two lines, no picture); `osdi25_slides_wu_yuanpei p.19` "Insight: Out-of-Order Execution with In-Order Commit" with a CPU pipeline diagram borrowed from architecture; `osdi25_slides_zhang_dingyan p.12` "GPU servers are connected with compute fabrics ... Underutilized during inference serving" ending in the boxed question "Why not using compute fabrics for model loading?"; `nsdi26_slides-mao p.5` "Sequential Optimization Looks Wrong / The first reaction is right ... Two design choices fix that."
   *Apply:* choose one shape; do not put an architecture on the insight slide.

21. **When there are several insights, number them and give each its own slide, then show the architecture.**
   *Evidence:* 27/120 decks have a numbered series of same-kind headlines; insight series include "Insight 1: Minimize added privacy noise before training / Insight 2: Use a lightweight VAE model and capture field correlations / Insight 3: Domain-specific encoding" (`nsdi26_slides-zhou_yajie p.13-15`, then `p.16` "PrvTel System"); "Key Idea #1: Cross check inputs and telemetry" and "Key idea #2: Redundancy in telemetry enables corroboration" (`nsdi26_slides-krentsel p.12, p.14`, then `p.23` "Our system: CrossCheck / We combine these two insights to design our system"); "Insight 1: Aggregate bandwidth across servers" and "Insight 2: Overlap cold-start stages" (`nsdi26_slides-lou p.13, p.20`, then `p.24` "HydraServe Architecture"); "Insight-1: Finite System interaction / Insight-2: Symbolic Execution is feasible" (`nsdi26_slides-patel p.15-16`).
   *Apply:* two or three insights, each answering one challenge from rule 23.

## E. Goals and challenges

22. **Goals are three short nouns, stated once, and reused as table columns.**
   *Evidence:* stats.md goal flag: 39/120 (32%); 20/120 decks have a Goal/Requirement/Design Principle headline.
   *Exemplars:* `osdi25_slides_zhu_jinhao p.6` "Goal / #1 Accuracy: On par with the state-of-the-art plaintext semantic search. #2 Efficiency: Sub-linear to the size of the database. #3 Security"; `nsdi26_slides-zhou-starfish p.14` an operator quote ("I want to practically get the most performance out of my network while staying failure-resilient.") decomposed into "High performance / Fault tolerance / Deployability", which then label the radar on `p.15` and the evaluation takeaways on `p.46`; `osdi25_slides_frank_reginald p.7` five numbered "Reliable Communication Requirements"; `nsdi26_slides-mondal p.6` "Our Goal: Remove the manual model building bottleneck in model-based testing"; `nsdi26_slides-zhou-titrate p.5` "The goal is not to eliminate drops, but to control the queues" alone on a dark slide; `osdi25_slides_jiang_yuxuan p.11` system logo plus four "Goals:" bullets; `nsdi26_slides-wu-yongji p.11` "Goal / Design an elastic system to bridge dynamic workload and resources."
   *Apply:* if you showed a "none achieves all three" table, the goals slide is redundant; do one or the other.

23. **Challenges are enumerated (two or three), each phrased as a why-it-is-hard sentence, often ending in a question.**
   *Evidence:* stats.md challenge flag: 72/120 (60%); 50/120 have "Challenge" in a headline; 22/120 enumerate them as "Challenge 1 / C1 / #1" in text.
   *Exemplars:* `nsdi26_slides-wu-yongji p.16` "Challenges / 1 How to handle preemptions at mid-step? 2 How to opportunistically harvest the dynamic resources? 3 How to balance load across rollout workers?" with an icon per row; `nsdi26_slides-qi p.15` three cards "1. State Consistency / 2. Lifecycle Semantics / 3. Integration Constraints"; `osdi25_slides_wu_yuanpei p.18` "A scalable OS rendering service with fine-grained parallelization faces 3 challenges: C1: State Dependency, C2: Drawing Order Dependency, C3: Interface Dependency"; `nsdi26_slides-karimi p.8` "Challenge 1: Sampling Gap Function Is Expensive ... Efficient progress without repeated Gap(I) sampling?"; `nsdi26_slides-bhardwaj p.21` "Challenge 1: Too much gradient traffic" as an annotated diagram; `nsdi26_slides-guan-yu p.6` "Challenges of Online Profiling & Troubleshooting / 1 Overwhelming Data Volume ... ~100MB/s per worker ... ~1TB/s total / 2 Needle in a Haystack".
   *Apply:* one challenge per line, a number in each, and a question mark at the end of at least one.

24. **Pair each challenge with its technique, either in a two-column table or by alternating slides.**
   *Evidence:* Only 3/120 decks (bhardwaj, chai_xiaohu, shen_weihai) number both the challenges and the solutions with matching indices, but the pairing itself is common in looser forms.
   *Exemplars:* `nsdi26_slides-guo-zerui p.16` "Proposed Techniques" two-column table "C1: Hardware non-programmability → T1: Sender-driven admission control / C2: Implicit transmission → T2: CSFQ-inspired transport stack / C3: Fine-grained traffic monitoring → T3: Runtime hardware capacity probing", followed by one slide per T; `osdi25_slides_chai_xiaohu p.13-19` alternating "Gap1: Control-path latency" then "AFaaS's Design#1-Shorten Control Path", Gap-2 / Design#2, Gap-3 / Design#3; `osdi25_slides_giortamis_emmanouil p.10` one slide carrying "Challenge #1: Fidelity", a chart with "98.9% drop", a red "Problem:" box and a green "Key idea:" box; `osdi25_slides_shen_weihai p.25, p.51` "Challenge#1: 2PC isn't fault-tolerant" ... "Solution#3: Selective rollbacks"; `nsdi26_slides-li-zhenyu p.19` a "Challenge1 Run in production without disruption" callout placed on the mechanism's workflow diagram; `nsdi26_slides-lee p.16` "Challenge #1: How to understand user QoE in the link-level RAN? / Solution: Frame-level insights into app QoE" on one slide.
   *Apply:* the table form (guo-zerui) is the cheapest and lets you show it again as the summary.

25. **Requirements can be derived on-slide from the measurements rather than asserted.**
   *Evidence:* 6/120 decks run an Observation series (rule 17) and 20/120 have a Goal/Requirement/Design Principle headline; the decks below do both and link them with arrows.
   *Exemplars:* `nsdi26_slides-wang-chendong p.9` "Design Principles from NVMe-oF Characteristics" mapping each Observation to a principle ("Network RTT ≪ Storage RTT → Consider Storage State ... Backward-Propagated Queueing → INT-assisted"); `nsdi26_slides-zeno p.14` "SwitchBFT: Design Principles" with three arrows from requirement to mechanism and a green summary box "Same performance and fault tolerance as CFT without signatures or cryptography in the switch"; `nsdi26_slides-cai p.9` "Design Principles" three bullets; `nsdi26_slides-wu-shaofeng p.24` "Design goals from the lessons".

## F. The design walkthrough

26. **Design gets a bit under half of the slides, and evaluation starts around 72% of the way in.**
   *Evidence:* Over the 82/120 decks where both a design-start headline and an evaluation headline are detectable, the design span is median 45% of logical slides (p25 33%, p75 55%). stats.md: first "Evaluation/Experiments/Results" headline at median 0.715 of the deck (p25 0.31, p75 0.83, n=90); design_overview flag in 89/120 (74%).
   *Exemplars:* `osdi25_slides_shen_weihang p.10-31` (design) then `p.32` "Is XSched Effective?"; `nsdi26_slides-wu-yongji p.9-20` then `p.21` "Evaluation: Setup"; `nsdi26_slides-zhang-zhihao p.7-16` then `p.17` "Evaluation Setup".
   *Apply:* for a 25-slide talk, 10-12 design slides, evaluation from slide 18.

27. **Overview-then-zoom is the dominant walkthrough; idea-first derivation is the alternative.**
   *Evidence:* In a 20-deck manual review of headline sequences and contact sheets, 16/20 show one architecture or "at a glance" slide and then one slide per component; 4/20 (agarwal-anup, lei-yiran, zhou-starfish, zhang_dingyan) derive the design step by step from the insight without an architecture slide. The regex over all 82 detectable design spans finds an explicit Overview/Architecture/Workflow headline opening the span in only 12/82, because many overviews carry the system name instead ("Harp: System Overview", "PlanB At a Glance", "Our system: CrossCheck").
   *Exemplars (overview):* `nsdi26_slides-hu-jiayu p.5` "Harp: System Overview" diagram annotated with three actions; `nsdi26_slides-wu-yongji p.15` "System Overview" three boxes, preemptible vs reserved halves; `nsdi26_slides-guan-yu p.9` "EROICA Overview" five numbered pipeline stages with stage 3-4 highlighted "Key Design"; `nsdi26_slides-zhang-zhihao p.7` "PlanB At a Glance" three stacked boxes that become Step 1, 2, 3 on `p.8-14`; `nsdi26_slides-xue-chuanyu p.25` "KeepON architecture" Core plus Module #1/#2; `nsdi26_slides-lou p.24` architecture with paper section numbers (§4.1, §5, §6).
   *Exemplars (derivation):* `nsdi26_slides-lei-yiran p.42-80` "How do we get there?" → "Pretend scale-up is free" → "But scale-up is not free, so FAST pipelines it"; `nsdi26_slides-agarwal-anup p.18-23` insight → "Coordinate fair link fraction" → "Probe for link capacity".
   *Apply:* default to overview-then-zoom; use derivation only when the design is one algorithm.

28. **The overview slide is built up over builds, with challenge/contribution labels attached to each box.**
   *Evidence:* stats.md §1: median 16.1% of pages are build steps and 50/120 decks (42%) have 25% or more; 12/82 detectable design spans open with an Overview/Architecture/Workflow headline by regex, 16/20 in manual review.
   *Exemplars:* `osdi25_slides_mohoney_jason p.14-17` "Quake: An Adaptive Approach" appears four times, each build adding a component and a colored "Challenge: ... / Contribution: ..." caption pair, ending with the headline result "1.25x-28x lower query latency"; `nsdi26_slides-sabanic p.37-46` the "Key idea: Nested virtualization" diagram evolves across ten pages into the CVM-partitioning architecture; `nsdi26_slides-krentsel p.23` "Our system: CrossCheck / We combine these two insights to design our system, which (1) Harden ... (2) Validate".
   *Apply:* draw the final architecture once, then hide layers.

29. **One mechanism per slide, headline = role label + what it does.**
   *Evidence:* Verbatim mechanism headlines: "Preemption: Continue with Partial Rollout / Adaptive: Bubbles of Request-level Offload / Adaptive: Partial Response Offload / Reactive: Continuous Inter-device Balancing" (`nsdi26_slides-wu-yongji p.17-20`); "T1: Sender-driven Admission Control" (`nsdi26_slides-guo-zerui p.19`); "Level-1: Preempt Pending Command / Level-2: Preempt In-flight Command / Level-3: Preempt Running Command" (`osdi25_slides_shen_weihang p.24-26`); "Step 1 - Range Conversion / Step 2 - The Linearized B+-Tree / Step 3 - Vectorization & SIMD" (`nsdi26_slides-zhang-zhihao p.8, p.11, p.12`); "OSCAR Design 1: Batched Least Square ... Design 4: Ensuring Fairness (optional)" (`nsdi26_slides-zhang-zhaochen p.37-55`); "Fingerprint Extraction: Which functions need Fingerprints? / How to define function behavior? / Details" then "Compare & Localize" (`nsdi26_slides-guan-yu p.11-17`). Only 10/82 design spans have two or more literally numbered step headlines; most use role words.
   *Apply:* pick one scheme (Step N, Level N, Design N, or role words) and hold it.

30. **Thread one worked example through the mechanisms.**
   *Evidence:* 45/82 design spans mention "example / e.g. / scenario" in headline or text; in the 20-deck manual review, 8/20 carry a single concrete example across three or more slides.
   *Exemplars:* `osdi25_slides_huang_yibo p.14-19` "Example Transaction Workflow" with five numbered steps bolded one per build ("① Txn1 locks A and reads it (A = 6) ... ⑤ Txn2 read of C is denied") and two "Takeaway" boxes at the end; `osdi25_slides_mohoney_jason p.20-27` "Cost-Driven Maintenance: Example" computing "Ci = Oc + Ai λ(si) = 2.1μs" before and "Csplit = 1.56μs" after a split; `osdi25_slides_shen_weihang p.7` "Example: AI Conference on Intel NPU ... ≈ 800 ms Video Freeze" introduced in motivation and closed by `p.34` "Application: AI Video Conference with XSched"; `nsdi26_slides-lei-yiran p.51-57` "Example of incast-free transfer stages" with a 4x4 send/receive matrix; `nsdi26_slides-krentsel p.15-22` one A-B link with "75 →" and "2 →" counters reused for R1-R4.
   *Apply:* the example's numbers should be small enough to compute in your head on stage.

31. **Reveal the system name late enough that the problem is owned first, but not after the midpoint.**
   *Evidence:* 80/120 titles have the "Name: subtitle" form; the name first appears in body text at median 0.37 of logical slides (p25 0.23, p75 0.54); 21/79 decks mention it within the first quarter, 22/79 not until after the half. Split: about even between early and late reveal; recommendation is the first third, because decks that wait past the midpoint (e.g., `nsdi26_slides-zhang-zhaochen p.35`, `osdi25_slides_wang_zheng p.27`) spend more than half the talk before saying what they built. Contribution-first openers are rare (4/120; stats.md contributions flag 22/120 covers any "contributions" slide).
   *Exemplars (early claim):* `nsdi26_slides-zhou-starfish p.2` "Status quo: Leaf-spine / Our work: Starfish / +56% throughput / No hardware upgrade"; `nsdi26_slides-agarwal-anup p.5` "FRCC: first CCA that provably ensures fairness".
   *Exemplars (insight-then-name):* `osdi25_slides_shen_weihang p.16` "XQueue Abstraction" (16 of 36); `nsdi26_slides-krentsel p.23` "Our system: CrossCheck" (23 of 30).

## Slide-by-slide script for the first 8 slides

Spine: `osdi25_slides_shen_weihang` (XSched, OSDI 2025, 36 pages), with alternates from other decks. Page numbers are PDF pages.

1. **Title.** `osdi25_slides_shen_weihang p.1`: "XSched: Preemptive Scheduling for Diverse XPUs", system name in accent color, five authors, speaker underlined, "IPADS, Shanghai Jiao Tong University", two logos, 21 words. Alternate with artifact badges: `osdi25_slides_huang_yibo p.1`.
2. **Domain is everywhere.** `p.2` "XPUs are Widely Adopted": product logos for GPUs/NPUs/TPUs/ASICs/FPGAs and three scenario icons (Autonomous Vehicles, Cloud Services, Edge Devices), 21 words, no chart. Alternate bare-number hook: `nsdi26_slides-zhou-titrate p.2` "6.1 billion".
3. **The setting, with the first numbers.** `p.3` "XPU Multitasking is Common": "Cloud: improve utilization, save cost / One XPU can serve tens of job instances" and "Edge: limited XPU resources / 30+ tasks are deployed on 1~2 Orin GPU". Alternate: `nsdi26_slides-wu-yongji p.4` "Rollout Dominates Time / Over 70% time is spent on rollout!".
4. **The requirement, revealed by a build.** `p.4-5` "Diverse Scheduling Requirements of Apps": four requirement tiles (SLO / DDL, Fairness / Throughput, Realtime Latency, Responsiveness), then the build adds the one-line thesis "Task preemption is a crucial mechanism to meet diverse application needs".
5. **Problem #1, as a timeline diagram.** `p.6` "Issues of Native Hardware Scheduling / #1 Most XPUs lack preemption support / Non-preemptive FCFS policy is naturally embedded in the HW, FW, and drivers" with Non-Preemptive vs Preemptive timelines and "HoL Blocking => Unpredictable Perf. Degradation".
6. **Running example with a measured pain number.** `p.7` "Example: AI Conference on Intel NPU": a screenshot of the video call, a frame-latency monitor, and "≈ 800 ms Video Freeze" against "40 ms (25 FPS)". This example returns as `p.34` "Application: AI Video Conference with XSched". Alternate: `osdi25_slides_jiang_yuxuan p.2` BLOOM incident.
7. **Problem #2 and the approach in one picture.** `p.8-9` "#2 Hardware schedulers are not flexible": Mechanism vs Policy split, "No Runtime Feedback & Task Info", "only naive, baked-in policy"; then `p.10` "Approach: Host-Managed Scheduling" flips the same picture so policies live in a "Host Scheduler" with "Software-defined Policies" and "Task Preemption".
8. **Existing solutions fail, named.** `p.11-12` "Existing Solutions are not GENERAL": "Existing Solutions, e.g., Effisha [PPoPP'17], FLEP [ASPLOS'17], REEF [OSDI'22]" with three red X labels "#1 Not Portable (designed for certain GPU, while new XPUs emerging) / #2 Not Evolvable / #3 Not Uniform". Alternate table form: `nsdi26_slides-hosseini p.5`.

What follows in the spine, for continuity: `p.13` "Challenges for General XPU Scheduling / #1 Complex SW Stack / #2 Diverse HW Capabilities"; `p.14-15` "Opportunity: XPU Programming Paradigm" with the boxed insight "An XPU task can be abstracted as a sequence of commands executed on a command queue"; `p.16` "XQueue Abstraction: XPU Command Queue" (first design slide and first mention of the abstraction's name); `p.18` the pivot question "Yes, but how to implement it on diverse XPUs?"; `p.21` "Our Solution: Multi-level Hardware Model"; `p.24-26` Level-1/2/3, one per slide; `p.32` "Is XSched Effective?".

## Where the corpus disagrees, and what to do

- Outline slide: 16/120 have one, 104/120 do not. Skip it.
- Speaker marking: bold 15/27 vs underline 5/27 vs none 7/27. Bold.
- Venue on title: 12/27 show it, 15/27 do not. Show a small chip; the PDF is read later.
- Opening move: 69/120 importance-first vs 19/120 pain-first vs 9/120 question-first. Importance-first is the safe default, but every strong pain-first opener (`nsdi26_slides-agarwal-anup p.2`, `osdi25_slides_jiang_yuxuan p.2`) also carries its number on the same slide; if you open with pain, bring the number with it.
- Labeled insight slide: 64/120 with, 56/120 without. Label it.
- Numbered challenge-to-technique pairing: 3/120 do it with matching indices, 22/120 enumerate challenges only. Enumerate, and show the two-column table (`nsdi26_slides-guo-zerui p.16`) because it doubles as your summary slide.
- System-name reveal: 21/79 in the first quarter, 22/79 after the half. Aim for the first third.
