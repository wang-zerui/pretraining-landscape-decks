# Figures, diagrams, charts, and builds

USENIX OSDI/NSDI talk decks are picture-first: 82.9% of all non-title, non-build pages in the 120-deck corpus carry a figure, the typical page holds about 25 vector drawing objects, and the dominant idiom is a box-and-arrow diagram or a re-plotted chart drawn *for the slide* rather than lifted from the paper (33 of the 50 decks I classified by eye are redrawn-dominant, 11 pasted-dominant). Diagrams are built up over 2 to 4 pages, dimmed or highlighted to steer the eye, and results charts are almost always accompanied by the takeaway written on the slide (a headline that states the claim, a boxed strip under the chart, or an arrow with the number). The failure modes are equally consistent: paper figures pasted with 8 to 10 pt fonts, four to six charts per slide, and bullet lists animated one line at a time.

Corpus numbers below come from `stats.md` (deterministic extraction) or from counts I ran over `meta.json`/`text.md` of all 120 decks; visual claims come from 67 contact sheets (12 pages each) and 30 full-size pages I viewed. PDF paths: `corpus/{osdi25,nsdi26}/<deck_id>.pdf`; rendered pages: `.../scratchpad/corpus/decks/<deck_id>/pages/pNNN.png`.

## A. Diagram culture

1. **Put a figure on almost every slide.** A text-only slide is the exception and is reserved for a question, a one-sentence insight, or a summary.
   *Evidence:* 82.9% (2604/3140) of non-title, non-build pages contain at least one embedded raster image or at least 10 vector drawing objects; 62.8% (1973/3140) contain a raster image. Per deck, the median share of figure-bearing slides is 90.2%; 82/120 decks are at 80% or above and only 4/120 fall below 50%. stats.md: median 1.8 raster images and 24.85 vector drawing objects per page per deck.
   *Exemplars:* nsdi26_slides-guo-shixian p.2 (cloud/Internet/client box-and-arrow ecosystem), osdi25_slides_lyerly_robert p.17 (DB, replication worker, cache as three icons on a dark slide), nsdi26_slides-lu-jun p.4 (server-to-phone diagram with two problem boxes).
   *Apply:* if a slide has no figure, ask whether it is a deliberate question/insight/summary slide; otherwise draw the thing you are describing.

2. **Redraw for the slide; paste from the paper only as a last resort.** Slide-native diagrams use 5 to 10 labeled boxes, thick arrows, one accent color, and 18 pt or larger labels; pasted paper figures bring 8 pt fonts and sub-figure captions that nobody in row 20 can read.
   *Evidence:* of the 50 decks whose contact sheets I classified, 33 are redrawn-dominant, 11 pasted-dominant, 6 mixed. Only 2/120 decks keep a "Figure N:" caption as extractable text (nsdi26_slides-lu-runwei p.3 "Figure 2: Packet rate - real vs. synthetic traces (CAIDA)", nsdi26_slides-liu-jia p.33 "Figure 4: Accuracy of distance estimation."). stats.md: the per-deck "fine print" floor (10th-percentile glyph size) has median 13.7 pt, p10 9.8 pt; 26/119 decks have a floor under 12 pt and 12/119 under 10 pt (osdi25_slides_he 8.3, nsdi26_slides-cai 6.0, nsdi26_slides-rossman 5.0, nsdi26_slides-guan-yu 8.0 among them).
   *Exemplars (do):* osdi25_slides_wang_zheng p.36 (2x2 speedup grid re-plotted, values printed on bars), nsdi26_slides-hosseini p.14 (single bar chart re-plotted in deck colors), osdi25_slides_sanjith_athlur p.24 (two-line chart, 3 labels, huge fonts).
   *Exemplars (don't):* osdi25_slides_chai_xiaohu p.22 (six pasted sub-panels plus a table), nsdi26_slides-heo p.27 (pasted FPS traces with the paper caption "(a) The highest-only case: all users with Very High RQ"), nsdi26_slides-mao p.13 (two pasted charts with 9 pt legends; deck body-min 9 pt per stats.md).
   *Apply:* re-plot every results chart at slide size with at most 4 series; if you must paste, crop to one panel and re-type the axis labels.

3. **The box-and-arrow diagram is the house idiom for background, problem, and design.** Components are rounded rectangles, data flow is a labeled arrow, the failing or interesting element gets the single accent color.
   *Evidence:* stats.md `design_overview` flag fires in 89/120 decks (74%); arrow glyphs appear in the extracted text of 64/120 decks (312 pages); numbered step markers ("Step 1", circled digits, "(1)") appear in 38/120 decks (150 pages).
   *Exemplars:* nsdi26_slides-guan-yu p.9 ("Key Design": five numbered stages, each with a two-line caption, arrows between them), nsdi26_slides-fang p.4 ("The S-IDA Protocol: How It Works", circled 1-5 down the left), nsdi26_slides-zhu-jingyuan p.14 (crawl/replay pipeline "1. Crawl ... 4. Problematic rewrites"), nsdi26_slides-cui p.24 (swimlane per rank with metrics numbered 1-5 below).
   *Apply:* number the stages on the diagram and use the same numbers in the headline of the design slides that follow.

4. **Icons, logos and emoji are normal, but as labels not decoration.** Logos say "who uses this" or "what we compared against"; emoji faces mark a bad or good outcome; small icons stand for server/phone/user.
   *Evidence:* emoji glyphs occur in the extracted text of 48/120 decks (294 pages); check/cross glyphs in 26/120 decks (97 pages); 13/120 decks (30 pages) print an attribution line ("Source:", "Credits: Flaticon.com", "Image source:").
   *Exemplars:* nsdi26_slides-li-zhenyu p.2 (AWS/YouTube/TikTok logos beside downdetector outage graphs, "Statistics from downdetector.com"), nsdi26_slides-patel p.3 (Katran, Unimog logos under "eBPF in Production"), osdi25_slides_shen_weihang p.34 (angry face beside "Stuttering!", smiling face beside "No screen freeze, smooth!"), nsdi26_slides-sabanic p.27 (function/runtime icons, footer "Credits: Flaticon.com"), osdi25_slides_lin_jinkun p.4 ("Image source: https://pytorch.org/blog/straggler-mitigation/").
   *Apply:* one icon family per deck, and credit third-party images in a small footer line.

5. **Show the real artifact: screenshots of incidents, code, traces, and consoles carry the motivation.** A highlighted excerpt of a postmortem, a profiler timeline, or a console error is treated as evidence and is annotated with a red box.
   *Evidence:* "incident/postmortem/outage" appears in 9/120 decks (25 pages); GitHub URLs appear in 57/120 decks, 24 of them on a slide other than the last (i.e., pointing at a real issue or repo mid-talk, not just the thanks slide); code fragments are extractable from 71/120 decks (358 pages).
   *Exemplars:* nsdi26_slides-li-zhenyu p.6 ("Summary of Windows Azure Service Disruption on Feb 29th" screenshot with orange-highlighted phrases, footnoted URLs), nsdi26_slides-krentsel p.2 (three news screenshots of outages plus a stacked-bar outage count "From Decentralized SDN, SIGCOMM '24", headline "Network outages continue to happen"), nsdi26_slides-zhu-jingyuan p.13 ("Live web page" vs "Archived copy" screenshots, red box "No dropdown on hover", console trace "Uncaught ReferenceError: Logger is not defined"), nsdi26_slides-guan-yu p.3 (Nsight/DCGM profiler screenshots).
   *Apply:* crop hard, enlarge, box the one line that matters, and put the source URL in a footnote.

6. **Photograph the hardware when the paper is about hardware.**
   *Evidence:* the words photo/testbed/prototype/hardware appear in 64/120 decks; visually confirmed hardware-photo slides in 5 of the 50 decks I classified.
   *Exemplars:* osdi25_slides_shen_weihang p.28 ("Supported & Evaluated XPUs": eight product photos, one per accelerator), nsdi26_slides-sankhe p.25 (BlueField die shot next to "DPU Opportunities"), nsdi26_slides-kataria p.57 (EDFA amplifier board photo beside the schematic; p.59 Raman amplifier unit), nsdi26_slides-liu-jia p.29 ("Experimental Setup": RFID readers, tags, deployments), nsdi26_slides-cai p.5 (aerial photos "Prometheus 1GW AI Cluster", "Hyperion 5GW AI Cluster").
   *Apply:* one photo per device, labeled with the exact SKU.

## B. Running examples and before/after panels

7. **Carry one small running example through the design section.** The same 2-rank / 4-node / 3-slot toy is drawn on the problem slide, then modified on each design slide.
   *Evidence:* 19/120 decks have an "Example", "Running example" or "Case Study" headline (51 pages); osdi25_slides_leblanc_hayley alone titles 11 consecutive pages "Running example" (p.32-p.42) and returns with "Back to our example" (p.68).
   *Exemplars:* osdi25_slides_lin_jinkun p.8 ("An Example in Timeline View": 2-stage PP, 2 microbatches, F/B blocks) reused on p.11 as the what-if input; nsdi26_slides-sankhe p.33 to p.36 ("Host View": one hash table and four requested keys, filled in over four pages); osdi25_slides_huang_yibo p.14 to p.19 ("Example Transaction Workflow", six pages); nsdi26_slides-xiang-iceberg p.26 to p.29 ("Example: domain name comparison (Bind 9)").
   *Apply:* pick the smallest instance that exhibits the bug, draw it once, and never change its layout.

8. **Mark comparison panels with two plain labels and one accent color, and put "(Ours)" on our panel.** The corpus labels are literal: "Before / After", "Intended / Reality", "Native / XSched", "Existing ... / Ours".
   *Evidence:* 41/120 decks have a headline containing Existing, Traditional, Today, Prior, Reality, Strawman, "vs." or "w/o" (117 pages); the legend label "(Ours)" is extractable in 5/120 decks (nsdi26_slides-agarwal-anup, nsdi26_slides-miao-whitebox, nsdi26_slides-xue-chunyu, nsdi26_slides-yan, osdi25_slides_he); "strawman/naive" appears in 10/120 decks (23 pages).
   *Exemplars:* nsdi26_slides-patel p.11 ("Verifier Bugs Break the Safety Barrier": left column "Intended" ends in a green "blocked" box, right column "Reality" ends in a red "loaded -> OOB kernel access" box, CVE numbers underneath), osdi25_slides_mohoney_jason p.26 ("Before Split | After Split" with a red "The catch:" strip), nsdi26_slides-cai p.12 ("Use Case: 100K-GPU AI Supercluster", Before / After building icons with an arrow), osdi25_slides_lin_jinkun p.11 ("Straggling trace" -> "Step 1: Adjust" -> "Step 2: Simulate" -> "Straggler-free trace", T = 6s becomes T_ideal = 4.5s), osdi25_slides_shen_weihang p.34 ("Native" row vs "XSched" row of the same app, "9.26 x reduction"), nsdi26_slides-agarwal-anup p.4 -> p.5 (2x2 grid of CCAs; on p.5 the top-left panel becomes "FRCC (Ours)" and the headline flips from "All past CCAs starve flows under noise" to "FRCC: first CCA that provably ensures fairness").
   *Apply:* same geometry left and right, grey for the old world, accent for ours, and write the delta between the panels as a number.

9. **The "existing systems vs ours" table is a check/cross grid with our row highlighted.**
   *Evidence:* check/cross glyphs in 26/120 decks; comparison tables of this shape confirmed on nsdi26_slides-miao-whitebox p.6, nsdi26_slides-cui p.5, nsdi26_slides-guan-yu p.5, nsdi26_slides-guo-shixian p.9, osdi25_slides_wang_zheng p.33.
   *Exemplars:* nsdi26_slides-miao-whitebox p.6 ("Comparison of existing software switches": rows Whitebox switch, SONiC-vs, SONiC-simu, SONiC-bmv2, and a green row "MirSwitch(Ours)"; headline "Why cannot we use existing emulators"), nsdi26_slides-guan-yu p.5 ("Monitoring Sees Wide, Profiling Sees Deep - Can We Have Both?": three columns, checks and crosses per column, third dark column "Online Profiling? Combine both strengths ... WIDE + DEEP How?"), nsdi26_slides-cui p.5 ("No existing tool spans the full stack and regression": five cards, FLARE card red-bordered).
   *Apply:* three to five rows, two to four criteria, our row last and colored; state in the headline what the table proves.

## C. Results charts

10. **Make the headline the claim, not the metric.** The chart title is a sentence with the number in it; "Evaluation" alone is reserved for section dividers.
   *Evidence:* stats.md: 42.5% of headlines are 5+ word sentences, and `up_to_x` ("up to N x") appears in 109/120 decks (91%); 9/120 decks prefix results with "Result N:" / "Insight N:" / "Observation N:" (28 pages).
   *Exemplars:* osdi25_slides_sanjith_athlur p.24 "Okapi improves tput by up to 80%", nsdi26_slides-lei-yiran p.88 "FAST achieves 1.2-1.3x higher algorithmic bandwidth than the best NVIDIA baseline", nsdi26_slides-hosseini p.16 "Overhead is three orders of magnitude lower", nsdi26_slides-cui p.26 "Runtime overhead is negligible at thousand-GPU scale", nsdi26_slides-zhou_yajie p.18 "Result 1: PrvTel generated data is closer to real data", nsdi26_slides-lu-runwei p.9 "Temporal Fidelity: 41%~76% Improvement", nsdi26_slides-gu p.17 "Application interaction is the largest, yet overlooked".
   *Apply:* write the headline first, then keep only the chart that proves it.

11. **Grouped bars for cross-system comparison, lines for scaling, CDFs for tails; rarely anything else.**
   *Evidence:* in the 41 full pages and 55 sheets I viewed, every end-to-end comparison slide was a grouped bar chart (osdi25_slides_wang_zheng p.36, nsdi26_slides-lei-yiran p.88, osdi25_slides_wang_zhuang p.35, nsdi26_slides-fan p.12, nsdi26_slides-zhou_yajie p.18, nsdi26_slides-bhatnagar p.28); throughput-vs-time or throughput-vs-size is a line chart (osdi25_slides_sanjith_athlur p.24, nsdi26_slides-wu-yongji p.22, nsdi26_slides-agarwal-anup p.5); tails are CDFs (CDF/P99 text in 17/120 decks, 49 pages: osdi25_slides_shen_weihang p.32, nsdi26_slides-cui p.27, nsdi26_slides-hosseini p.16). Pie charts appear only for study breakdowns (nsdi26_slides-li-zhenyu p.12, osdi25_slides_jiang_yuxuan p.20).
   *Apply:* default to a grouped bar; use a log axis only when the headline says "orders of magnitude" (nsdi26_slides-lei-yiran p.90).

12. **Annotate the takeaway on the chart itself: an arrow with the number, a highlighted bar, or a conclusion strip.** Three interchangeable devices; the corpus uses at least one on nearly every results chart I viewed.
   *Evidence:* "N x" markers in extracted text in 51/120 decks (124 pages); `takeaway`-style phrases (Takeaway, Key insight, Observation, Lesson) in 51/120 decks (150 pages); stats.md `takeaway` flag 20/120, `insight` 63/120.
   *Exemplars (arrow + number):* osdi25_slides_wang_zheng p.3 ("1.44x Gap" red arrow spanning the sorted-GPU latency curve), nsdi26_slides-chaudhry p.4 ("~4x" red double arrow on the SSD price line), nsdi26_slides-fan p.12 ("1.43x up" and "82.7% down" beside the bars), osdi25_slides_shen_weihang p.35 ("1.41x" on the CDF), nsdi26_slides-bhardwaj p.38 ("34x" and "4.3x" with "Better performance" / "More robustness" axis arrows).
   *Exemplars (highlighted bar):* nsdi26_slides-chaudhry p.12 ("Achieved" red hatched bar next to grey "Ideal"), osdi25_slides_wang_zhuang p.35 (grey callout "3.5x speedup" over a red box grouping the three models it applies to).
   *Exemplars (conclusion strip):* nsdi26_slides-zhou_yajie p.18 to p.21 (green box under each chart, e.g. "PrvTel's VAE is cheap to train and to store"), nsdi26_slides-bhatnagar p.28 ("Takeaway: Constant communication rounds helps Obsidian outperforms all other baselines while scaling up on bidders and RTT"), nsdi26_slides-sabanic p.31 ("Up to 27x lower data transfer latency compared to CVMs"), nsdi26_slides-liu-jia p.33 (red banner "The error is reduced by 64.7% compared to raw-RSSI methods").
   *Apply:* every results chart gets exactly one of the three devices, in the accent color.

13. **Name baselines by what they are, color ours consistently, and make the baseline the neutral color.**
   *Evidence:* the word "baseline" appears in 28/120 decks (52 pages) and 62% of decks have a `setup` slide; in the charts I viewed, "ours" is the saturated accent (red in osdi25_slides_wang_zheng p.36 "WLB-LLM", purple in nsdi26_slides-lei-yiran p.88 "FAST", blue in osdi25_slides_sanjith_athlur p.24 "Okapi 6-of-9" vs red-dashed "Coupled 6-of-9", green in nsdi26_slides-zhou_yajie p.18 "PrvTel") while baselines are grey, hatched, or hollow.
   *Exemplars:* osdi25_slides_wang_zheng p.35 (setup slide defines "Plain-4D: 4D parallelism implementation for Llama3 training" and "Fixed-4D: Plain-4D + Fixed-length Packing" before p.36 uses them as legend entries), nsdi26_slides-bhatnagar p.27 (three baselines described in prose, then reused as legend names on p.28-p.30), nsdi26_slides-gu p.18 (horizontal bars, dashed leaders to a "Prior works" column reading "No prior work" for the top bar).
   *Apply:* introduce baseline names on the setup slide and never rename them in a legend.

14. **Chart text must clear the slide's own body size; say which direction is better.**
   *Evidence:* stats.md smallest-body-text median is 18 pt (64/119 decks at 18 pt or above) yet the fine-print floor median is 13.7 pt, and the gap is almost always chart text; only 4/120 decks carry a machine-readable "lower/higher is better" label, and I found it drawn as an axis annotation in 3 more.
   *Exemplars (do):* osdi25_slides_sanjith_athlur p.24 (green vertical "Higher is better" as the y-axis title), nsdi26_slides-sabanic p.25 and p.31 (red vertical "Lower is better" arrow at the right edge, "Hard ceiling" callout on the CVM curve), nsdi26_slides-bhardwaj p.38 (block arrows "Better performance" up and "More robustness" right, plus a grey diagonal "Better"), nsdi26_slides-zhou-starfish p.48 ("Better" arrow, callouts "A university DC", "A private enterprise DC", "Same #switches, #servers, #links").
   *Exemplars (don't):* nsdi26_slides-mao p.13, osdi25_slides_chai_xiaohu p.21 (legends with six or more entries at 9 pt).
   *Apply:* legend and tick labels at 18 pt or more, at most 4 series, one "better" arrow.

15. **One chart per claim; two at most, side by side, for the same claim on two datasets.**
   *Evidence:* the claim-per-slide decks (nsdi26_slides-zhou_yajie p.18-p.21, nsdi26_slides-hosseini p.13-p.16, nsdi26_slides-lei-yiran p.88-p.90, nsdi26_slides-bhatnagar p.28-p.30) each use one chart per page; the dense decks pack four to six (osdi25_slides_chai_xiaohu p.22-p.24, nsdi26_slides-heo p.25-p.36, osdi25_slides_cui_yaotian p.23 four pie charts).
   *Exemplars:* nsdi26_slides-lu-runwei p.9 (two panels "(a) CAIDA" and "(b) DC" for one claim), nsdi26_slides-hosseini p.14 ("Three numbers to take away": one bar chart with dashed leaders to tiles "78%", "53%", "4.3"), nsdi26_slides-cui p.27 (small-multiple CDFs but one labeled verdict per row: "Healthy", "Unhealthy-GC", "Unhealthy-Sync").
   *Apply:* if a slide needs a second chart, it needs a second slide.

16. **Big-number tiles are the accepted way to show deployment scale or a summary statistic without a chart.**
   *Evidence:* confirmed on nsdi26_slides-guo-shixian p.3, nsdi26_slides-guan-yu p.18, nsdi26_slides-cui p.26, nsdi26_slides-hosseini p.14.
   *Exemplars:* nsdi26_slides-guo-shixian p.3 ("Why It Matters": "63% of all network incidents happen in the Internet", "78% of severe (P0/P1) events are Internet-related", "2,000+ incidents detected by Skyline in 2025"), nsdi26_slides-guan-yu p.18 ("Evaluation in Production": "1.5 Years, ~100K-GPU Clusters", "6,144 GPUs", "80+ Cases", "97.5%"), nsdi26_slides-cui p.26 ("0.43%" latency overhead, "1.5 MB" log per GPU).
   *Apply:* three tiles, one big number and a one-line caption each.

## D. Builds and animations

17. **Build diagrams and charts, not bullet lists.** The corpus animates: a diagram appearing component by component, a packet or request moving through it, callouts landing on a chart, a table filling row by row, and an answer box dropping onto a dimmed slide.
   *Evidence:* stats.md: build steps are a median 16.1% of pages, 50/120 decks (42%) have 25% or more build pages, 23/120 have none. From my run-length pass over `meta.json`: 604 build runs in 97 decks; 46.9% (283) are 2 pages, 20.5% (124) 3 pages, 14.1% (85) 4 pages, 5.3% (32) 8 pages or more; median 3 pages, p90 6 (note: the detector only catches near-identical consecutive pages, so builds that add a large element are undercounted).
   *Exemplars (diagram reveal):* nsdi26_slides-scazzariello p.25 to p.33 (nine pages: one packet walks Splitter -> queue -> "PAUSE" -> "RESUME" -> Packet Reconstructor), osdi25_slides_cui_yaotian p.13 to p.21 (on-disk layout gains one block per page), nsdi26_slides-sankhe p.27 to p.30 (three challenge questions land on the DPU/CPU/memory diagram one per page), osdi25_slides_lyerly_robert p.17 to p.22 (warning sign, then explosion, then STOP sign appear on the replication path), osdi25_slides_wang_zheng p.7 to p.12 (4D parallelism composed one dimension per page, p.9 adds a pink "OOM!" over the un-sharded strawman).
   *Apply:* 2 to 4 clicks per diagram; each click should be something you would point at.

18. **Reveal a chart in the order you would explain it: axes, then baseline, then ours, then the number.**
   *Evidence:* confirmed on nsdi26_slides-chaudhry p.2 -> p.4 (empty price axes, line, "~4x" arrow) and p.10 -> p.12 (empty axes, grey "Ideal" bar, red "Achieved" bar), osdi25_slides_sanjith_athlur p.23 -> p.24 (axes and "Higher is better" first, two lines second), osdi25_slides_wang_zhuang p.34 -> p.35 ("6.8x speedup" callout, then "3.5x speedup" on a second model group), nsdi26_slides-ramanujam p.15 to p.18 (one annotation arrow per page on a distance curve), nsdi26_slides-saxena p.6 to p.10 (three callouts land on a request/latency/CPU trace, then the red banner "Controllers are unaware of how latent factors evolve and impact performance!"), osdi25_slides_mohoney_jason p.30 to p.33 (comparison table filled row by row, then "Takeaways: 1. Quake: 28x (parallel) and 5x (single-thread) lower search latency than partitioned indexes").
   *Apply:* three clicks: frame, baseline, ours-with-number.

19. **Dim what is done, highlight what is live.** Finished steps go 30-40% grey; the active card, code fragment, or pipeline stage gets a colored border.
   *Evidence:* confirmed on nsdi26_slides-miao-whitebox p.4 to p.6 (bullets 1 and 2 grey out as item 3 becomes the focus), nsdi26_slides-li-zhenyu p.7 to p.10 (steps (1)-(3) grey as (4) appears, ending in the red box "Without proper checking, recovery can become a deadly source of new failures!"), nsdi26_slides-gu p.22 to p.24 (case "PostgresOp-429" fades when "PostgresOp-600" is introduced), nsdi26_slides-rossman p.41 to p.44 (a blue box moves across "Filter + Data Type(s) + Callback" and the matching code token), nsdi26_slides-zhu-jingyuan p.15, p.16, p.19 (the active pipeline stage is green, the rest are washed out), nsdi26_slides-guo-shixian p.6, p.7, p.10 (one of three insight cards gets a red border per section), nsdi26_slides-zhou-starfish p.46 -> p.47 (two of three takeaways dim to leave one).
   *Apply:* keep the whole picture on screen; never delete, only dim.

20. **Answer a question headline with an overlay on the dimmed slide.**
   *Evidence:* stats.md `question_headline` fires in 64/120 decks (53%). Confirmed overlays: osdi25_slides_wang_zheng p.3 -> p.4 ("Are We Fully Utilizing Our GPUs?" / "Unfortunately, No!" chart, then p.4 dims it and drops in "What are the causes of the workload imbalance? How can we resolve the imbalance?"), nsdi26_slides-ramanujam p.13 -> p.14 (dark-red box "Current approaches naively use memory and stress compute to tame drift. A poor fit for SoCs." then a green "Key Idea:" box), nsdi26_slides-liu-jia p.28 (red banner "Reduces the time overhead by 99.8%" over the lookup-table steps), nsdi26_slides-chaudhry p.9 -> p.12 (text-only "But, are we getting all the performance we paid for?" answered by the Ideal/Achieved bars).
   *Apply:* question on one page, the chart or box that answers it on the next.

21. **Do not build text, and do not exceed about six steps.** Line-by-line bullet builds inflate the PDF and give the audience nothing to look at.
   *Evidence:* the 12 decks with a build run of 8 or more pages (osdi25_slides_bhat_shreesha 28, osdi25_slides_schuermann_leon 23, nsdi26_slides-zhao-liangyu 22, nsdi26_slides-scazzariello 21, nsdi26_slides-seyhani 19, nsdi26_slides-zhang-wei 17, nsdi26_slides-lei-yiran 15, nsdi26_slides-karanika 14, osdi25_slides_leblanc_hayley 11, nsdi26_slides-shawger 10, nsdi26_slides-zhang-zhaochen 8, osdi25_slides_sun_xun 8) account for the corpus outliers of 128 and 166 PDF pages; osdi25_slides_leblanc_hayley p.26 to p.31 adds one sentence per page under "Setting up the problem", osdi25_slides_bhat_shreesha p.46 to p.48 does the same. Meanwhile 23/120 decks use no builds at all and stay under 35 pages (nsdi26_slides-patel 29 pages, nsdi26_slides-hu-michael 27, osdi25_slides_jiang_yuxuan 32). Split: 42% of decks are build-heavy (25%+), 19% have none.
   *Recommendation:* build only pictures, cap a run at 4 to 6 pages, and print a no-build PDF for the USENIX upload if the built version exceeds roughly 60 pages.

## E. Catalogue of recurring visual idioms

22. **Timeline / Gantt with idle bubbles.** Horizontal bars per worker or stream, gaps hatched or circled in red.
   *Exemplars:* nsdi26_slides-cui p.24 (CPU thread / GPU comp. stream / GPU comm. stream per rank, gaps labeled with circled metric numbers), nsdi26_slides-wu-yongji p.18 ("Adaptive: Bubbles of Request-level Offload": preemptible and reserved rows, two red ellipses around the empty tail), osdi25_slides_lin_jinkun p.11 (F/B blocks per rank, "T = 6s" vs "T_ideal = 4.5s"), nsdi26_slides-lei-optical p.19 to p.24 (per-port queue slots advancing with a clock icon "Time slice = 0" then "= 1").
   *Evidence:* idle/bubble/stall vocabulary in 14/120 decks (37 pages); "timeline" in 7/120.

23. **Ideal vs achieved bar.** Two bars, grey "Ideal" and accent "Achieved", or an ideal line on a throughput plot.
   *Exemplars:* nsdi26_slides-chaudhry p.12, nsdi26_slides-bhardwaj p.38 (callout "ideal throughput && per-iteration checkpointing").
   *Evidence:* "ideal" appears in 15/120 decks (27 pages).

24. **Red cross over the strawman.**
   *Exemplars:* nsdi26_slides-wu-yongji p.13 ("Limitation of Existing Architectures": red circled crosses on the Train blocks of "Colocated Architecture" and "Decoupled Architecture"), osdi25_slides_wang_zheng p.9 (pink "OOM!" over the un-sharded long-context input), nsdi26_slides-guo-shixian p.8 (devil icon "Fake subnet A", red cross on the probe, red "Consequence: Missing inbound (client-to-cloud) direction incidents."), nsdi26_slides-fang p.9 (red-cross cards "High Memory Overhead" beside green-check cards "Hash Fingerprints").
   *Evidence:* cross glyphs in 14/120 decks (36 pages).

25. **Check/cross grid of existing systems vs ours.** See rule 9; exemplars nsdi26_slides-miao-whitebox p.6, nsdi26_slides-guan-yu p.5, nsdi26_slides-cui p.5, nsdi26_slides-guo-shixian p.9.

26. **Stacked or horizontal breakdown bar with prior-work leaders.**
   *Exemplars:* nsdi26_slides-gu p.17 -> p.18 (four horizontal bars 42/30/23/5%, then dashed leaders to "Sieve OSDI'22, Anvil OSDI'24 ... No prior work"), nsdi26_slides-krentsel p.2 (stacked Major/Medium/Minor outage bars per year), nsdi26_slides-gu p.19 -> p.20 (treemap of failure patterns, the 64% "Semantic violations" block first).
   *Evidence:* "breakdown" in 7/120 decks (12 pages).

27. **Small multiples with the same axes, ours in the first cell.**
   *Exemplars:* nsdi26_slides-agarwal-anup p.5 (FRCC (Ours), BBR, Copa, Cubic in a 2x2 grid), osdi25_slides_wang_zheng p.36 (Model 550M / 7B / 30B / 70B), osdi25_slides_shen_weihang p.32 (ten CDF cells, one per XPU, "reduce the P99 latency by up to 2.11x compared with native").
   *Apply:* identical axis ranges in every cell or the comparison is void.

28. **Real-screenshot evidence with a red box and a source line.**
   *Exemplars:* nsdi26_slides-li-zhenyu p.6, nsdi26_slides-zhu-jingyuan p.13 and p.18 ("Fail to load" red box on a Google page), nsdi26_slides-krentsel p.2. See rule 5.

29. **Hardware photo grid.**
   *Exemplars:* osdi25_slides_shen_weihang p.28, nsdi26_slides-kataria p.57 and p.59, nsdi26_slides-liu-jia p.29, nsdi26_slides-cai p.3 (map-style grid of datacenter photos). See rule 6.

30. **Persistent architecture with the live stage highlighted.**
   *Exemplars:* nsdi26_slides-zhu-jingyuan p.15 / p.16 / p.19, nsdi26_slides-guan-yu p.9, nsdi26_slides-yan p.14 -> p.15 (architecture dimmed under a beige question box "How to construct an Index Structure"). See rule 19.

31. **Numbered-circle step callouts on one diagram.**
   *Exemplars:* nsdi26_slides-fang p.4, nsdi26_slides-bhatnagar p.26 ("OBSIDIAN Workflow", steps 1-6 around browser, advertisers and ad exchange), nsdi26_slides-guo-shixian p.11 ("1. Detect -> 2. Reroute -> 3. Repair detect -> 4. Reroute back"), nsdi26_slides-kataria p.49 to p.52 (talk outline as four numbered cards revealed one at a time).
   *Evidence:* step markers in 38/120 decks.

32. **Big-number tiles.** nsdi26_slides-guo-shixian p.3, nsdi26_slides-guan-yu p.18, nsdi26_slides-hosseini p.14, nsdi26_slides-cui p.26. See rule 16.

## F. Do / don't summary drawn from the corpus

- Do redraw: 33/50 classified decks; the readable results pages cited in rules 10-15 are all re-plotted. Don't paste six sub-panels (osdi25_slides_chai_xiaohu p.22, nsdi26_slides-heo p.27).
- Do state the claim in the headline and again as an arrow or strip on the chart; 91% of decks make an "up to N x" claim somewhere, and the good ones put it on the chart (osdi25_slides_wang_zheng p.3, nsdi26_slides-fan p.12, nsdi26_slides-zhou_yajie p.18).
- Do build diagrams in 2-4 steps and charts in 3 (frame, baseline, ours). Don't build bullets (osdi25_slides_leblanc_hayley p.26-p.31) or run a build past 6 pages (12/120 decks do, and they produce the 100+ page PDFs).
- Do label direction ("Higher is better", "Lower is better") and keep every glyph inside a chart at 18 pt or more; 26/119 decks let chart text fall under 12 pt.
- Do keep baseline names stable from the setup slide to every legend (osdi25_slides_wang_zheng p.35 -> p.36).
- Do credit borrowed images in a footer (13/120 decks do; osdi25_slides_lin_jinkun p.4, nsdi26_slides-chaudhry p.2, nsdi26_slides-sabanic p.27).
