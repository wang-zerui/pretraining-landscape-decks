# Token-dedup MoE All-to-All & co-activation KL expert placement (Primus)

URL: https://app.notion.com/p/44095647fb2a81f9a60aec644b2d8d80?pvs=204

Here is the result of "fetch" for the Page with URL https://app.notion.com/p/44095647fb2a81f9a60aec644b2d8d80 as of 2026-12-24T18:38:22.461Z:
<page url="https://app.notion.com/p/44095647fb2a81f9a60aec644b2d8d80">
<ancestor-path>
<parent-data-source url="collection://ca8e198a-c473-4a1e-9548-62b56f47ff92" name="🏗️ Industrial Pretraining Architecture & Infra Tech Landscape (2026)"/>
<ancestor-2-database url="https://app.notion.com/p/76eec04f21284f68b8fa4d54ff512573" title=""/>
</ancestor-path>
<properties>
{"Category":"Expert-Parallel Communication","Core Mechanism":"Ports ROCm/Megatron-LM PRs #165/#166 into Primus atop Megatron-Core v0.19 (no third\\_party fork) by pairing rank-level Triton token deduplication with offline Kernighan-Lin co-activation expert placement. PrimusDedupAlltoAllTokenDispatcher (moe\\_token\\_dedup, optional moe\\_token\\_dedup\\_weighted\\_combine) packs one 16-byte-aligned \\[hidden \\| local\\_ids \\| probs\\] wire row per (token, EP rank) via \\_pack\\_token\\_dedup\\_kernel, fans out locally via expand\\_token\\_dedup\\_received, and pre-reduces outputs on the host rank before combine A2A via reduce\\_token\\_dedup\\_expert\\_output. Offline CMOE\\_CAPTURE=1 shards feed tools/moe\\_expert\\_placement/build\\_expert\\_[placement.py](http://placement.py) (zero-diagonal co-activation counts + balanced hierarchical KL partitioning with --nodes) to produce placement.json, while expert\\_[placement.py](http://placement.py) remaps routes in slot space and expert\\_placement\\_checkpoint\\_[patches.py](http://patches.py) keeps torch\\_dist checkpoints keyed by global expert ID.","Granularity":"Technique","Impact / Measured Results":"Qwen3-30B-A3B on 1 node x 8xMI300X (48 layers, 128 experts, top-8, TP1 EP8, seq 4096, GBS 128, MBS 1, BF16, rocm/primus:v26.8, MCore v0.19.2, 30 iters x 3 repeats, mean iters 11-30): step time 11375 +/- 61 ms (baseline) -> 10767 +/- 56 ms (-5.3%, dedup) -> 10695 +/- 6 ms (-6.0%, dedup+placement); A2A rows/token 8.00 -> 5.34 (-33%) -> 4.50 (-44%); CUDA-event A2A time/step (dispatch+combine, fwd+bwd) 3509 -> 2409 ms (-31%) -> 2322 ms (-34%), cutting A2A share from 30% to 21%; loss identical to \\~1e-5. Docs report ROCm MCore reference savings of -3.6% to -4.0% (dedup) and -4.9% to -5.9% (dedup+placement). 41 GPU + 34 CPU unit tests pass. Requires alltoall, dropless, ETP=1, no CUDA graphs, \\<=256 local experts, and no\\_load\\_optim: true if placement changes. NOT disclosed: multi-node RDMA gains, long-run placement drift, Triton pack/unpack vs A2A split.","Layer":"Training Infra","Maturity":"Open-source available","Reference":"https://github.com/AMD-AGI/Primus/pull/1367","Source":["Primus"],"Technique":"Token-dedup MoE All-to-All & co-activation KL expert placement (Primus)","url":"https://app.notion.com/p/44095647fb2a81f9a60aec644b2d8d80"}
</properties>
<iconMetadata>null</iconMetadata>
<content>
## Core idea

In top-k MoE training over Megatron-Core's standard <code>MoEAlltoAllTokenDispatcher</code>, whenever a token routes to <code>m > 1</code> experts hosted on the <b>same EP rank</b>, stock all-to-all sends <code>m</code> identical hidden vectors of dimension <code>H</code> in dispatch and ships <code>m</code> separate rows back in combine (<code>8.00</code> rows/token for top-8 Qwen3-30B-A3B). Worse, stock contiguous placement (<code>expert_id // local_experts</code>) scatters frequently co-activated experts across distant ranks, leaving most routing slots stranded on different GPUs.

Primus PR #1367 (merged 2026-12-19, commit <code>c8f7656</code>, porting ROCm/Megatron-LM PRs #165 and #166 without patching <code>third_party/Megatron-LM</code>) combines <b>token-deduplicated All-to-All</b> with <b>offline co-activation expert placement</b> and <b>global-ID checkpoint compatibility</b>:

1. <b>Triton-packed dedup dispatch & pre-reduced combine (</b><b><code>moe_token_dedup</code></b><b>)</b> — <code>PrimusDedupAlltoAllTokenDispatcher</code> (<code>token_dedup_dispatcher.py</code>, <code>token_dedup.py</code>) deduplicates tokens per <code>(token, destination EP rank)</code> into one packed wire row containing <code>[hidden_state | inline local expert IDs | probs]</code>, padded to a 16-byte row boundary via <code>dedup_payload_width</code> (avoiding the unaligned <code>16,392 B</code> BF16+metadata stride that stalls RCCL). <code>_pack_token_dedup_kernel</code> packs once before <code>all_to_all</code>, <code>expand_token_dedup_received</code> fans out local copies on the receiving rank, and <code>reduce_token_dedup_expert_output</code> / <code>weighted_reduce_token_dedup_expert_output</code> (<code>moe_token_dedup_weighted_combine</code>) sum local expert outputs <b>before</b> returning one combined row per <code>(token, rank)</code>.
2. <b>Route capture & KL co-activation graph partitioning (</b><b><code>moe_expert_placement</code></b><b>)</b> — Running a brief capture pass with <code>CMOE_CAPTURE=1</code> dumps per-rank routing shards (<code>iter_*_mb*_rank*.pt</code> via <code>capture.py</code>). Offline tool <code>tools/moe_expert_placement/build_expert_placement.py</code> computes <code>coactivation_counts</code> (winner-first tie-breaking), zeroes the matrix diagonal, and runs balanced Kernighan-Lin (<code>kl_partition</code>, max <code>3*E</code> iterations) to maximize intra-rank co-selection weight—supporting hierarchical <code>--nodes</code> splitting (inter-node first, intra-node second) to emit <code>placement.json</code>.
3. <b>Slot-space forward indirection + global-ID checkpoint invariance</b> — Instead of permuting router weights or saved checkpoint IDs, <code>expert_placement.py</code> translates router global IDs into local slot space during forward permutation (<code>Global -> Slot</code>), while <code>expert_placement_checkpoint_patches.py</code> keys <code>torch_dist</code> distributed checkpoints by global expert ID. Any placement loads any <code>torch_dist</code> checkpoint across EP sizes without expert weight mismatches (note: distributed optimizer states are buffer-positional, requiring <code>no_load_optim: true</code> if placement changes, and legacy <code>torch</code> format checkpoints are refused).

## Impact & evaluation boundaries

Measurements reported in [AMD-AGI/Primus PR #1367](https://github.com/AMD-AGI/Primus/pull/1367) and [docs/features/moe\_token\_dedup\_expert\_placement.md](https://github.com/AMD-AGI/Primus/blob/c8f7656/docs/features/moe_token_dedup_expert_placement.md):

- <b>End-to-end 1-node × 8×MI300X ablation (</b><b><code>Qwen3-30B-A3B</code></b><b>: 48 layers, 128 routed experts, top-8, TP1 EP8, seq 4096, GBS 128, MBS 1, BF16, </b><b><code>rocm/primus:v26.8</code></b><b>, MCore v0.19.2, resumed from 2000-iter fineweb-edu checkpoint with </b><b><code>moe_aux_loss_coeff 1e-3</code></b><b>; 30 iters × 3 repeats, mean over iters 11–30)</b>:
  - <b>Step time</b>: baseline <code>11375 ± 61 ms</code> -> <code>moe_token_dedup</code> <code>10767 ± 56 ms</code> (<b>-5.3%</b>) -> <code>dedup + placement</code> <code>10695 ± 6 ms</code> (<b>-6.0%</b>).
  - <b>All-to-All rows/token</b>: baseline <code>8.00</code> -> <code>dedup</code> <code>5.34</code> (<b>-33%</b>) -> <code>dedup + placement</code> <code>4.50</code> (<b>-44%</b>).
  - <b>All-to-All time/step (CUDA events wrapping </b><b><code>_AllToAll</code></b><b>, fwd+bwd, dispatch+combine)</b>: baseline <code>3509 ms</code> -> <code>dedup</code> <code>2409 ms</code> (<b>-31%</b>) -> <code>dedup + placement</code> <code>2322 ms</code> (<b>-34%</b>).
  - <b>All-to-All share of step time</b>: <code>30%</code> (baseline) -> <code>21%</code> (dedup) -> <code>21%</code> (dedup + placement).
  - <b>Loss parity</b>: all 3 arms match within <code>~1e-5</code> across tested steps.
- <b>Documentation (</b><b><code>docs/features/moe_token_dedup_expert_placement.md</code></b><b>) ROCm/Megatron-LM reference numbers</b>: top-8 rows/token <code>8.0 -> 5.3 -> 4.5</code>; step-time reductions <code>-3.6% to -4.0%</code> (<code>dedup</code> alone) and <code>-4.9% to -5.9%</code> (<code>dedup + placement</code>).
- <b>Verification</b>: <code>tests/unit_tests/megatron/moe/test_token_dedup.py</code> — 41 GPU + 34 CPU unit tests passed; compatible with Primus-Turbo attention and grouped GEMM.
- <b>Boundaries & NOT disclosed</b>: Requires <code>moe_token_dispatcher_type: alltoall</code>, dropless routing, <code>ETP = 1</code>, <code>no CUDA graphs</code>, and <code><= 256</code> local experts per rank; changing placement mid-run requires <code>no_load_optim: true</code> (legacy <code>torch</code> checkpoints rejected). <b>NOT disclosed</b>: multi-node <code>--nodes > 1</code> RDMA step-time gains, placement drift/re-capture cadence beyond 30 iterations, or separate timing breakdown of Triton pack/unpack/reduce kernels vs wire <code>_AllToAll</code>.

## Public resources

- [AMD-AGI/Primus PR #1367](https://github.com/AMD-AGI/Primus/pull/1367) — "Co-activation expert placement for the all-to-all dispatcher, with route capture", merged 2026-12-19 (commit <code>c8f7656</code>); MI300X Qwen3-30B-A3B benchmark table, unit test counts, constraints.
- [docs/features/moe\_token\_dedup\_expert\_placement.md](https://github.com/AMD-AGI/Primus/blob/c8f7656/docs/features/moe_token_dedup_expert_placement.md) — user guide, YAML config flags (<code>moe_token_dedup</code>, <code>moe_token_dedup_weighted_combine</code>, <code>moe_expert_placement</code>), and <code>CMOE_CAPTURE=1</code> workflow.
- [primus/backends/megatron/core/transformer/moe/token\_dedup.py](https://github.com/AMD-AGI/Primus/blob/c8f7656/primus/backends/megatron/core/transformer/moe/token_dedup.py) & [token\_dedup\_dispatcher.py](https://github.com/AMD-AGI/Primus/blob/c8f7656/primus/backends/megatron/core/transformer/moe/token_dedup_dispatcher.py) — Triton pack/expand/reduce kernels, 16-byte <code>dedup_payload_width</code>, <code>PrimusDedupAlltoAllTokenDispatcher</code>.
- [primus/backends/megatron/core/transformer/moe/expert\_placement.py](https://github.com/AMD-AGI/Primus/blob/c8f7656/primus/backends/megatron/core/transformer/moe/expert_placement.py) & [tools/moe\_expert\_placement/build\_expert\_placement.py](https://github.com/AMD-AGI/Primus/blob/c8f7656/tools/moe_expert_placement/build_expert_placement.py) — slot-space permutation, KL partitioning, <code>expert_placement_checkpoint_patches.py</code>.
- Upstream ROCm origins: <code>ROCm/Megatron-LM</code> PR #165 (<code>--moe-token-dedup</code>) and PR #166 (<code>--moe-expert-placement</code>).

## Relationship to existing entries

This entry sits in the <b>EP All-to-All communication optimization</b> family alongside <mention url="https://app.notion.com/p/d471baa2bcdf452592855568ee99f726">DeepEP v2 (EP communication library)</mention> and <mention url="https://app.notion.com/p/3fa95647fb2a814984d4df8f84044f20">DeepEP token chunking for MoE training</mention>: whereas DeepEP implements low-level NVSHMEM/RDMA kernels (and already deduplicates per-rank transfers inside custom kernels), Primus achieves rank-level deduplication and co-activation clustering over <b>standard RCCL/NCCL PyTorch </b><b><code>_AllToAll</code></b> by packing inline metadata with 16-byte alignment inside Triton and decoupling logical vs physical expert IDs via <code>placement.json</code>. On the expert placement axis, it complements dynamic load-balancing schemes like <mention url="https://app.notion.com/p/dfc27fd2e9d443c9a0a0efd215bdc3da">MoonEP · dynamic redundant experts + online GPU planning + zero-copy static shapes</mention>, <mention url="https://app.notion.com/p/42595647fb2a819ea530f76a9ab7de5e">In-kernel redundant-expert planning for EP load balance (count once, plan everywhere: one cooperative kernel publishes route counts, plans aligned loads per NVLink domain, remaps routes by stable ordinal; DeepEP EPBuffer method lb_get_redundancy_mapping)</mention>, and <mention url="https://app.notion.com/p/3ff95647fb2a81bc8eaae0ef8a2817c6">Virtual-expert load balancing for HybridEP (MoonEP-style expert duplication in MCore)</mention>: those duplicate hot experts across ranks to equalize FLOPs/tokens per rank, while Primus swaps non-redundant experts using a KL graph partitioner to minimize cross-rank token fan-out without replicating parameters or altering checkpoints.

## Research follow-ups

- [ ] Benchmark multi-node (<code>--nodes > 1</code>) hierarchical KL placement on InfiniBand / RoCE clusters to quantify inter-node RDMA traffic reduction vs 1-node xGMI.
- [ ] Profile co-activation drift over 10k+ pretraining steps and determine optimal periodic re-capture / checkpoint-reload cadence (given <code>no_load_optim</code>).
- [ ] Measure standalone Triton pack/expand/reduce overhead vs <code>_AllToAll</code> wire savings across varying hidden sizes <code>H</code> and top-<code>k</code> counts.
- [ ] Evaluate combining KL co-activation placement with virtual/redundant hot experts for skewed routing regimes where balanced slot count (<code>E/EP</code>) creates load imbalance.

## Papers & slides

Companion deck (USENIX talk style, 26 logical slides / 30 PDF pages with build states, Chinese speaker notes; 18 SVG diagrams + 3 matplotlib PNG evaluation charts). Story card: P2 unnoticed fact (+ P4) — stock top-k All-to-All ships 8.00 rows/token (30% of step time) on Qwen3-30B-A3B because it duplicates multi-hit tokens per rank and ignores expert co-activation → 16B-aligned Triton dedup + KL graph placement + slot-space indirection cut A2A rows by 44% (<code>8.00 -> 4.50</code>), A2A time by 34% (<code>3509 -> 2322 ms</code>), and step time by 6.0% (<code>11375 -> 10695 ms</code>) on 8×MI300X.

<image source="notion-file-block://44095647-fb2a-81d9-bdcc-df9bdeec8fcd/570a786c-4e07-42be-9ee5-d9c9b0506b51?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d2_01_hook_a2a.svg">
Hook: Top-K All-to-All ships 8.00 hidden rows per token in both dispatch and combine directions
</image>

<image source="notion-file-block://44095647-fb2a-81bf-a088-ed346e26d914/a2a262cb-72e5-4acb-84dc-c8d67f54a7c3?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d2_02_bg_toy.svg">
Background (running example): 4 tokens, top-3 of 8 experts across 4 EP ranks (T0 & T3 hit both E0 and E1 on R0)
</image>

<image source="notion-file-block://44095647-fb2a-817d-8458-d4d698d94b1a/a2fd4053-76b9-4c17-a01b-d7e0a9cd5e05?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d2_03_bg_stock_a2a.svg">
Background: Stock All-to-All ships T0's H-dim vector twice to R0 for E0 and E1
</image>

<image source="notion-file-block://44095647-fb2a-8199-9182-d7191622cc38/7f322e78-6f4c-4f82-8e9f-64cd82abe694?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d2_04_suitor_drop.svg">
Suitor 1: Dropping tokens or capping hits alters routing and accuracy while failing to deduplicate kept pairs
</image>

<image source="notion-file-block://44095647-fb2a-8187-a67b-ccaf09a313fe/52f34f6f-5f59-4931-bcf5-bfaf69d9b8ba?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d2_05_suitor_dedup_only.svg">
Suitor 2: Token dedup alone plateaus at 5.34 rows/token when contiguous IDs strand co-active pairs remotely
</image>

<image source="notion-file-block://44095647-fb2a-81ad-82f0-d85e7828d5e6/5d8d0ca1-8e9a-4a2e-89c5-b8b8e335224d?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d2_06_villain.svg">
Villain: Dual blindness — rank-unaware All-to-All + co-activation-unaware contiguous expert order
</image>

<image source="notion-file-block://44095647-fb2a-8197-8d29-ccc297f84356/d3fd25dd-3026-448a-861d-2f723accf54c?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d2_07_dark_dilemma.svg">
Dark moment: Reordering experts breaks checkpoints & EP resharding; keeping contiguous order strands pairs
</image>

<image source="notion-file-block://44095647-fb2a-8113-9363-e78269484e29/e4382509-c1e8-4d33-838c-2f8fa3682d05?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d2_08_insight.svg">
Insight: Existing per-expert A2A vs Ours rank-deduped A2A + KL co-activation placement (R0=\{E0,E4\})
</image>

<image source="notion-file-block://44095647-fb2a-81ca-81cb-e30fa9fefecf/533b1a60-38b8-4b66-a73c-f219b884e0ca?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d2_09_overview.svg">
Overview: Offline route capture + KL build\_expert\_[placement.py](http://placement.py) feeding online PrimusDedupAlltoAllTokenDispatcher
</image>

<image source="notion-file-block://44095647-fb2a-81ae-aa1f-fec9d473402a/0178a7f5-987e-48e1-9321-cc7f563a0e58?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d2_10_q1_problem.svg">
Quest 1 problem: Multi-hit tokens duplicate H-dim payloads in both dispatch and combine All-to-All
</image>

<image source="notion-file-block://44095647-fb2a-8107-a7b1-d4608b17ecee/631ae504-d591-4ddf-af44-76420b67b4b9?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d2_11_q1_straw.svg">
Quest 1 strawman: Dropping duplicates leaves receiver blind or stalls RCCL on unaligned 16,392 B wire rows
</image>

<image source="notion-file-block://44095647-fb2a-8191-8e9e-ff81726914c8/bbeca056-879e-47dd-bc63-cf180e6b4877?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d2_12_q1_mech_s3.svg">
Quest 1 mechanism: 16B-aligned inline \[H \| ids \| probs\] Triton packing, local expand, and pre-combine reduce
</image>

<image source="notion-file-block://44095647-fb2a-81b6-b69e-c0dd2439275f/32e1e931-1e76-4db5-93cb-415d79fcf660?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d2_13_q2_problem.svg">
Quest 2 problem: Co-active pairs like (E0, E4) sit on separate ranks under contiguous ID ordering
</image>

<image source="notion-file-block://44095647-fb2a-8103-adbe-e77495b39491/d96630a8-fca5-45b2-9177-3437254c347c?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d2_14_q2_mech_s2.svg">
Quest 2 mechanism: CMOE\_CAPTURE=1 route capture + hierarchical KL swap partitioning into placement.json
</image>

<image source="notion-file-block://44095647-fb2a-81d8-a282-c133d87255fe/730fa97b-76f6-44bc-bcb6-bc5ed4282b2b?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d2_15_q3_problem.svg">
Quest 3 problem: Reordering slots in place mismatches checkpoint weights across placements or EP resharding
</image>

<image source="notion-file-block://44095647-fb2a-81f8-bc5f-c48c7429ccbd/b24027c1-7477-447f-93a6-8df7a15a18d6?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d2_16_q3_mech_s2.svg">
Quest 3 mechanism: Slot-space forward indirection + global-ID-keyed torch\_dist checkpoint patches
</image>

<image source="notion-file-block://44095647-fb2a-81ff-acac-f7f8611d4bbb/bd24c999-5e50-4b56-b732-92cc6b60e57b?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d2_17_together.svg">
Putting it together: 4 toy tokens routed through KL placement (9 dedup wires vs 12 stock)
</image>

<image source="notion-file-block://44095647-fb2a-81dc-81ba-e90c7e7bf050/95f322ab-0caf-400b-a84e-89d3d6a90d44?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d2_18_overhead_limits.svg">
Evaluation limits & compatibility: 41 GPU + 34 CPU tests pass; alltoall, dropless, ETP=1, no CUDA graphs, \<=256 local experts
</image>

GitHub backup folder: [decks/infra/2026-12-24-primus-moe-dedup-coactivation-placement](https://github.com/wang-zerui/pretraining-landscape-decks/tree/main/decks/infra/2026-12-24-primus-moe-dedup-coactivation-placement)

<file source="notion-file-block://44095647-fb2a-81c7-8440-d5b746ea6094/8b2cf2ce-b8da-4f3a-8367-93595c263c0f?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=2026-12-24-primus-moe-dedup-coactivation-placement.pptx" />

<pdf source="notion-file-block://44095647-fb2a-818b-bce3-fab1fbc03a0a/ba69fe74-8412-49f3-ae70-ff0958b12c1c?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=2026-12-24-primus-moe-dedup-coactivation-placement.pdf" />
</content>
</page>

<parent-data-source-schema url="collection://ca8e198a-c473-4a1e-9548-62b56f47ff92">
The SQLite table definition for this page's parent data source. Use these column names and option values to set this page's properties, create sibling pages, or query the data source.
Rows mode can also query it: it takes structured filters and sorts, returns up to 100 rows, and keeps mentions, links, and formatting in property values.
Some columns or options are omitted. Fetch collection://ca8e198a-c473-4a1e-9548-62b56f47ff92 for the full schema.
<sqlite-table>
CREATE TABLE IF NOT EXISTS "collection://ca8e198a-c473-4a1e-9548-62b56f47ff92" (
	url TEXT UNIQUE,
	createdTime TEXT, -- ISO-8601 datetime string, automatically set. This is the canonical time for when the page was created.
	"Category" TEXT, -- one of ["Attention & Long Context", "MoE & Routing", "Model Shape & Depth Scaling", "Optimizer & Stability", "Low-Precision & Quantization", "Parallelism Strategy", "Expert-Parallel Communication", "Comm/Compute Overlap", "Memory & Offload Scheduling", "Attention Kernels", "GEMM & MoE Kernels", "Kernel Fusion & Runtime", "Frameworks & Platform Stacks"]
	"Layer" TEXT, -- one of ["Model Architecture", "Training Infra", "Architecture × Infra Co-design", "Inference Infra"]
	"Granularity" TEXT, -- one of ["Technique", "Library / Framework (container)"]
	"Reference" TEXT,
	"Impact / Measured Results" TEXT,
	"Core Mechanism" TEXT,
	"Source" TEXT, -- JSON array with zero or more of ["Megatron-LM / MCore", "TransformerEngine", "DeepEP", "DeepGEMM", "HPC-Ops", "VeOmni", "Kimi K2", "Kimi K3", "GLM-4.5", "GLM-5 series", "DeepSeek V3.2", "DeepSeek V4", "MoonEP", "MagiAttention", "MAGI-1", "Step 5 Preview", "Instella-MoE", "DeepInfer", "TorchTitan", "Reflection Beam"]
	"Maturity" TEXT, -- one of ["Production-proven at scale", "Open-source available", "Newly proposed / early"]
	"Parent Library / Framework" TEXT, -- JSON array of page URLs relating to collection://ca8e198a-c473-4a1e-9548-62b56f47ff92 data source, you must "fetch" collection://ca8e198a-c473-4a1e-9548-62b56f47ff92 to query this column
	"Technique" TEXT
)
</sqlite-table>
</parent-data-source-schema>
