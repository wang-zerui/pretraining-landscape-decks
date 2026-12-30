# Dynamic MoE expert replication for Turbo DeepEP & alltoall (Primus)

URL: https://app.notion.com/p/44695647fb2a8174baedec75163f0536?pvs=204

Here is the result of "fetch" for the Page with URL https://app.notion.com/p/44695647fb2a8174baedec75163f0536 as of 2026-12-30T18:38:13.106Z:
<page url="https://app.notion.com/p/44695647fb2a8174baedec75163f0536">
<ancestor-path>
<parent-data-source url="collection://ca8e198a-c473-4a1e-9548-62b56f47ff92" name="🏗️ Industrial Pretraining Architecture & Infra Tech Landscape (2026)"/>
<ancestor-2-database url="https://app.notion.com/p/76eec04f21284f68b8fa4d54ff512573" title=""/>
</ancestor-path>
<properties>
{"Category":"Expert-Parallel Communication","Core Mechanism":"Online bounded-slot dynamic MoE expert replication in Primus (<code>primus/backends/megatron/core/transformer/moe/replica/</code>) for Turbo DeepEP and Megatron alltoall. Ranks all\\_gather <code>[R, E]</code> token counts and run an identical deterministic planner (<code>moe_replica_planner=ultraep|moonep</code>): <code>ultraep</code> binary-searches a per-rank token cap gated by <code>moe_replica_min_rows=1024</code>, <code>moe_replica_min_gain=0.1</code>, <code>moe_replica_scope=ep|node</code>, and <code>moe_replica_cross_node_cost</code>, while <code>ReplicaRouter</code> splits excess tokens into 4 plain-tensor replica slots/GPU (<code>176 MB/slot/layer</code>). Forward/backward concatenate <code>[W, S]</code> into a single Turbo <code>grouped_gemm</code> call, P2P weight pushes and grad returns run asynchronously (<code>moe_replica_async_comm</code>), <code>megatron.moe.replica_ddp</code> defers DDP <code>grad_ready</code> until slot grads drain, and <code>scheduler.py</code>/<code>pp_warmup_patches.py</code> restore per-microbatch slot weights across 1F1B, zero-bubble, and activation recompute.","Granularity":"Technique","Impact / Measured Results":"4-layer Muse Spark / DeepSeek-V3 proxy (256 experts top-8, seq=4096, BF16 Triton GEMM, Turbo DeepEP): on 2x8 MI355X EP16 skewed (<code>NCCL_IB_QPS_PER_CONNECTION=1 NCCL_MAX_P2P_NCHANNELS=16</code>), cuts step time from 1119.5 ms to 987.5 ms (-11.8%; +1.7% to -21.9% across 4 skew levels). On 2x8 MI355X EP64 emulation (2.6x/5.8x/7.8x skew), <code>ultraep node</code> cuts step time from 1161.9/1753.3/2069.5 ms to 1035.0/1049.5/1057.6 ms (-10.9%/-40.1%/-48.9% derived vs DeepEP; 15,829/15,611/15,491 vs 14,101/9,344/7,917 tok/s/GPU). On FineWeb-Edu real data (2x8 EP16), <code>ultraep node</code> drops step time by -9.5% (1089.2->985.9 ms) and -7.4% (1053.1->975.0 ms) with 0 cross-node copies. On 8x MI355X EP8: R1 wikitext -3.2%, synthetic skew w/ DDP overlap -21.3% (1327.2->1044.6 ms), PP2xEP4 per\\_step -3.4%, zero-bubble -3.2%, zbv -4.9%; memory 2.8 GB (4-layer) / 40.9 GB (58-layer V3) vs 327 GB (<code>moonep</code> OOM). NOT disclosed: real 8-node EP64 runs (CPU config check only); R1 microbatch-varying skew w/ EP overlap \\~3% slower; MegaMoE, TP, FP8/FP4, dedup, DeepseekV4MoE, bnxt NICs unsupported.","Layer":"Training Infra","Maturity":"Open-source available","Reference":"https://github.com/AMD-AGI/Primus/pull/1508","Source":["Primus"],"Technique":"Dynamic MoE expert replication for Turbo DeepEP & alltoall (Primus)","url":"https://app.notion.com/p/44695647fb2a8174baedec75163f0536"}
</properties>
<iconMetadata>null</iconMetadata>
<content>
## Core idea

Under skewed MoE routing on AMD Instinct MI355X clusters, a single hot logical expert stalls all EP ranks on Turbo DeepEP's synchronous dispatch-GEMM-combine barrier. Full expert mirroring (MoonEP-style) requires <code>L = E / EP</code> replica slots per layer (<code>32</code> slots at EP8 = <code>327 GB</code> across 58 DeepSeek-V3 layers, overflowing <code>288 GB</code> MI355X HBM), whereas offline trace placement cannot react to per-step routing skew or microbatch drift.

Primus PR #1508 (<code>primus/backends/megatron/core/transformer/moe/replica/</code>) keeps <code>B = 4</code> bounded plain-tensor replica slots per rank (<code>176 MB/slot/layer</code> on DeepSeek-V3; <code>40.9 GB</code> for 58 layers), pre-allocated as regular device tensors (not <code>nn.Parameter</code>, preserving checkpoints and off by default):

1. <b>Deterministic quota-capped & node-aware planner (</b><b><code>planner.py</code></b><b>, </b><b><code>routing.py</code></b><b>, </b><b><code>core/extensions/primus_turbo.py</code></b><b>)</b>: Once per step (or per microbatch), ranks <code>all_gather</code> <code>[R, E]</code> token counts and run an identical deterministic planner (<code>moe_replica_planner</code>: <code>ultraep</code> \| <code>moonep</code>). <code>ultraep</code> binary-searches a per-rank token cap in <code>[mean, max]</code>, gated by <code>moe_replica_min_rows=1024</code>, <code>moe_replica_min_gain=0.1</code>, <code>moe_replica_cost</code>, and <code>moe_replica_scope=ep|node</code> / <code>moe_replica_cross_node_cost</code> so intra-node XGMI slots fill before inter-node RoCE links (<code>moe_replica_block</code> tile alignment). <code>ReplicaRouter</code> deterministically remaps excess routed tokens to <code>(replica_rank, slot)</code> while keeping router bias and load-balancing loss over logical experts <code>E0..E7</code>.
2. <b>Single-launch slot GEMM, async P2P transport & DDP deferral (</b><b><code>transport.py</code></b><b>, </b><b><code>alltoall.py</code></b><b>, </b><b><code>patches/moe_patches/moe_replica_patches.py</code></b><b>)</b>: <code>storage.py</code> holds device weights and <code>main_grad</code> slots pushed asynchronously ahead of forward (<code>moe_replica_async_comm=true</code>). Forward and backward concatenate local and slot weights (<code>[W, S]</code>) into a single Turbo <code>grouped_gemm</code> call (supporting <code>wgrad_accum_fusion</code>). Slot <code>main_grad</code> accumulates across microbatches and returns asynchronously in owner-rank order. Because owner expert wgrads finish before peer slot gradients arrive, <code>megatron.moe.replica_ddp</code> defers <code>grad_ready</code> until replicated slots drain at step end so <code>overlap_grad_reduce</code> and <code>overlap_param_gather</code> remain active without premature bucket scaling or reductions.
3. <b>Pipeline-parallel slot scheduling & autograd restore (</b><b><code>scheduler.py</code></b><b>, </b><b><code>remap.py</code></b><b>, </b><b><code>patches/pp_warmup_patches.py</code></b><b>)</b>: Under <code>per_step</code>, slots stay pinned while later microbatches re-split locally on GPU; under <code>per_microbatch</code> (<code>moe_replica_replan_above</code>), slots stay sticky when <code>max/mean <= threshold</code> or push incremental deltas. Because interleaved 1F1B and activation recompute overwrite slots across microbatches, custom autograd functions enforce backward order, return active slot grads, and restore each microbatch's exact forward weight mapping before GEMM backward; <code>pp_warmup_patches.py</code> clears residual replica state during warmup passes.

## Impact & evaluation boundaries

- <b>4-layer Muse Spark / DeepSeek-V3 proxy (</b><b><code>256</code></b><b> experts top-8, </b><b><code>seq=4096</code></b><b>, BF16 Triton </b><b><code>grouped_gemm</code></b><b>, Turbo DeepEP)</b>:
  - <b>2x8 MI355X EP16 skewed (</b><b><code>NCCL_IB_QPS_PER_CONNECTION=1 NCCL_MAX_P2P_NCHANNELS=16</code></b><b>)</b>: DeepEP <code>1119.5 ms</code> (<code>1119.9 ms</code> default NCCL) → <code>ultraep</code> <code>987.5 ms</code> (<code>-11.8%</code>); across 4 skew levels: <code>+1.7%</code> to <code>-21.9%</code>.
  - <b>EP64 emulation on 2x8 MI355X (mock data, steps 201–300, layer-0 skew </b><b><code>2.6x</code></b><b> / </b><b><code>5.8x</code></b><b> / </b><b><code>7.8x</code></b><b>)</b>:
    - <code>2.6x</code> skew: DeepEP <code>1161.9 ms</code> (<code>14,101 tok/s/GPU</code>) vs <code>ultraep ep</code> <code>1037.7 ms</code> vs <code>ultraep node</code> <code>1035.0 ms</code> (<code>15,829 tok/s/GPU</code>, <code>-0.3%</code> vs <code>ep</code>, derived <code>-10.9%</code> vs DeepEP) vs <code>moonep node</code> <code>1098.8 ms</code>.
    - <code>5.8x</code> skew: DeepEP <code>1753.3 ms</code> (<code>9,344 tok/s/GPU</code>) vs <code>ultraep ep</code> <code>1105.5 ms</code> vs <code>ultraep node</code> <code>1049.5 ms</code> (<code>15,611 tok/s/GPU</code>, <code>-5.1%</code> vs <code>ep</code>, derived <code>-40.1%</code> vs DeepEP) vs <code>moonep node</code> <code>1165.6 ms</code>.
    - <code>7.8x</code> skew: DeepEP <code>2069.5 ms</code> (<code>7,917 tok/s/GPU</code>) vs <code>ultraep ep</code> <code>1097.0 ms</code> vs <code>ultraep node</code> <code>1057.6 ms</code> (<code>15,491 tok/s/GPU</code>, <code>-3.6%</code> vs <code>ep</code>, derived <code>-48.9%</code> vs DeepEP) vs <code>moonep node</code> <code>1138.5 ms</code>.
  - <b>FineWeb-Edu real data (</b><b><code>2x8 MI355X EP16</code></b><b>, 600 steps, steps 201–400)</b>: Job 1 DeepEP <code>1089.2 ms</code> (<code>15,042 tok/s/GPU</code>) → <code>ultraep ep</code> <code>987.9 ms</code> (<code>-9.3%</code>) → <code>ultraep node</code> <code>985.9 ms</code> (<code>-9.5%</code>, <code>0</code> vs <code>5–7</code> cross-node copies/step); Job 2 DeepEP <code>1053.1 ms</code> (<code>15,558 tok/s/GPU</code>) → <code>ultraep ep</code> <code>984.0 ms</code> (<code>-6.6%</code>) → <code>ultraep node</code> <code>975.0 ms</code> (<code>-7.4%</code>, <code>0</code> vs <code>5–6</code> cross-node copies/step).
  - <b>Single-node 8x MI355X (</b><b><code>EP8</code></b><b> & </b><b><code>PP2xEP4</code></b><b>)</b>: Balanced <code>1.05x</code> skew (<code>1002.5 → 1006.7 ms</code>, <code>+0.4%</code>); real R1 wikitext routes <code>1.31x</code> skew (<code>1106.7 → 1071.1 ms</code>, <code>-3.2%</code>); synthetic skew with <code>overlap_grad_reduce</code> + <code>overlap_param_gather</code> (<code>1327.2 → 1044.6 ms</code>, <code>-21.3%</code>); <code>PP2xEP4</code> <code>per_step</code> (<code>1453.7 → 1404.9 ms</code>, <code>-3.4%</code>); <code>patch_primus_pipeline</code> (<code>batch_p2p</code>): <code>1f1b</code> <code>1467.0 → 1421.1 ms</code> (<code>-3.1%</code>), <code>1f1b-interleaved</code> <code>1479.3 → 1423.5 ms</code> (<code>-3.8%</code>), <code>zero-bubble</code> <code>1437.5 → 1390.8 ms</code> (<code>-3.2%</code>), <code>zbv-formatted</code> <code>1632.7 → 1552.9 ms</code> (<code>-4.9%</code>).
  - <b>Overhead & async ablation</b>: Off-by-default parity (<code>1342.2 vs 1342.0 ms</code>, <code>+0.01%</code>); <code>moe_replica_async_comm: false</code> adds <code>75.3 ms</code> (<code>5.5%</code>) and <code>25.2 ms</code> (<code>2.5%</code>) on 2-node OV runs. Memory footprint: <code>176 MB/slot/layer</code> (<code>44.0M</code> elems BF16 weights + <code>main_grad</code>); <code>2.8 GB</code> (<code>0.7 GB/layer</code>) on 4-layer 4-slot proxy; <code>40.9 GB</code> on full 58-layer V3.
- <b>Evaluation boundaries (NOT disclosed / unsupported)</b>: Real 8-node EP64 cluster runs were not executed (configs verified on CPU only); R1-trace microbatch-varying skew with <code>overlap_moe_expert_parallel_comm</code> runs \~<code>3%</code> slower; <code>ionic</code> NICs require <code>NCCL_IB_QPS_PER_CONNECTION=1 NCCL_MAX_P2P_NCHANNELS=16</code> (#1666) while <code>bnxt</code> NICs are unsupported; incompatible with MegaMoE, TP, FP8/FP4 experts, token drop/dedup, offline placement, <code>DeepseekV4MoE</code>, and <code>patch_zero_bubble</code>.

## Public resources

- Primary PR: [AMD-AGI/Primus#1508 — Dynamic MoE expert replication for Turbo DeepEP and alltoall](https://github.com/AMD-AGI/Primus/pull/1508) (commit <code>1906cd3</code>, merged 2026-12-29)
- Technical guide: <code>docs/04-technical-guides/moe-expert-replication.md</code>
- Implementation: <code>primus/backends/megatron/core/transformer/moe/replica/{__init__.py,alltoall.py,planner.py,remap.py,routing.py,scheduler.py,storage.py,transport.py}</code>, <code>core/extensions/primus_turbo.py</code>, <code>core/transformer/muse_spark/moe.py</code>, <code>patches/moe_patches/moe_replica_patches.py</code>, <code>patches/pp_warmup_patches.py</code>, <code>patches/args/rocm_arg_validation.py</code>

## Relationship to existing entries

- Contrasts with full expert mirroring in <mention url="https://app.notion.com/p/dfc27fd2e9d443c9a0a0efd215bdc3da">MoonEP · dynamic redundant experts + online GPU planning + zero-copy static shapes</mention> and <mention url="https://app.notion.com/p/3ff95647fb2a81bc8eaae0ef8a2817c6">Virtual-expert load balancing for HybridEP (MoonEP-style expert duplication in MCore)</mention> by capping HBM via <code>moe_replica_slots=4</code> (<code>40.9 GB</code> vs <code>327 GB</code> on 58-layer V3) and enforcing node-aware RoCE cost gates (<code>ultraep</code> + <code>moe_replica_scope=node</code>).
- Complements <mention url="https://app.notion.com/p/44095647fb2a81f9a60aec644b2d8d80">Token-dedup MoE All-to-All & co-activation KL expert placement (Primus)</mention> (static KL placement & dispatch deduplication, currently mutually exclusive with dynamic replication) and builds atop <mention url="https://app.notion.com/p/d471baa2bcdf452592855568ee99f726">DeepEP v2 (EP communication library)</mention> via Turbo DeepEP and <mention url="https://app.notion.com/p/44595647fb2a819dbd28c2a5766e6d0e">Copy-engine (SDMA) FSDP2 all-gather & reduce-scatter via symmetric memory (Primus)</mention> in Primus.

## Research follow-ups

- [ ] Benchmark full 58-layer DeepSeek-V3 on real 8-node MI355X EP64 hardware (currently validated on 2-node 4-layer EP64 emulation only).
- [ ] Extend replica slots to support FP8/FP4 quantized expert weights and Tensor Parallelism alongside <code>DeepseekV4MoE</code>.
- [ ] Eliminate the \~3% slowdown under microbatch-varying skew when paired with <code>overlap_moe_expert_parallel_comm</code>.

## Papers & slides

- GitHub deck folder: [2026-12-29-primus-moe-dynamic-expert-replication](https://github.com/wang-zerui/pretraining-landscape-decks/tree/main/decks/infra/2026-12-29-primus-moe-dynamic-expert-replication)
- Companion deck (<code>.pptx</code> and <code>.pdf</code>):

<file source="notion-file-block://44695647-fb2a-812f-a1cc-e52b90f3ff2b/da0db470-6843-4d5f-b14a-6d98e4013752?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=2026-12-29-primus-moe-dynamic-expert-replication.pptx" />

<pdf source="notion-file-block://44695647-fb2a-8102-9819-d2b0efaf01ad/8f1ede2e-7520-43cd-985b-d52c8cd92aa5?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=2026-12-29-primus-moe-dynamic-expert-replication.pdf" />

### Slide architecture & mechanism figures

<image source="notion-file-block://44695647-fb2a-8100-a2b7-f13f2c1aacff/6b70b108-55b4-4d29-a857-cec31ec352e1?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d1_01_hook_moe.svg">
MoE All-to-All Under Skewed Routing
</image>

<image source="notion-file-block://44695647-fb2a-8138-8cc6-f83b6bac216f/a02ceaca-c880-4c40-b6a3-3df3cabbe3b3?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d1_02_bg_toy.svg">
Running Example: 2 Nodes x 4 EP Ranks, 8 Experts, B=4 Slots/GPU
</image>

<image source="notion-file-block://44695647-fb2a-818a-8579-fbbb1f8de648/285aae00-9b4a-4276-9dbc-d4f2110e9f55?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d1_03_bg_baseline.svg">
Stock Turbo DeepEP Dispatch Path
</image>

<image source="notion-file-block://44695647-fb2a-81ed-bf51-dcf5ffd18fa3/e3ea8043-f2ea-4284-8f30-5f7e9217516e?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d1_04_suitor_static.svg">
Suitor 1: Offline Placement Misses Skew
</image>

<image source="notion-file-block://44695647-fb2a-819f-b4d9-dd0f0d0ce129/026d84b3-94d1-47fd-a768-f2ca269dfe16?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d1_05_suitor_moonep.svg">
Suitor 2: Full Mirror (MoonEP) HBM Overflow
</image>

<image source="notion-file-block://44695647-fb2a-8180-924d-ef80db9b337d/5cfa93b3-30a6-4d58-80c3-b1275106f1ef?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d1_06_villain.svg">
Structural Culprit: Rigid 1-to-1 Expert Ownership & Isolated Hooks
</image>

<image source="notion-file-block://44695647-fb2a-8134-b724-dfb79f8b6500/684d3a1d-452d-490c-9d3e-b780e388177b?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d1_07_dark_dilemma.svg">
The Design Dilemma: Stall on Hot Ranks vs OOM on Full Mirrors
</image>

<image source="notion-file-block://44695647-fb2a-8136-95b6-d3a5756d7fe1/1a68f82d-2766-48e9-81e3-9d9b7500276f?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d1_08_insight.svg">
Insight: Bounded-Slot Dynamic Replication (4 Slots/GPU)
</image>

<image source="notion-file-block://44695647-fb2a-81ce-a0b5-e927cefcb576/2a6cf5fa-cb3f-4b20-9907-bdb1f2d09caf?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d1_09_overview.svg">
Primus Dynamic MoE Expert Replication Architecture
</image>

<image source="notion-file-block://44695647-fb2a-81a6-8c0d-d453b407eaa3/4601e202-a7e6-458d-8939-0dccc2af2cde?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d1_10_q1_problem.svg">
Problem 1: Node-Blind Replication Floods Inter-Node RoCE
</image>

<image source="notion-file-block://44695647-fb2a-81dd-a796-d6f6c50757fd/05a32b5a-bd27-493d-a513-80b817322ed0?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d1_11_q1_straw.svg">
Q1 Strawmen: Un-Gated Quotas vs Cost-Blind Exact Balance
</image>

<image source="notion-file-block://44695647-fb2a-8176-b75a-d2262470d69f/01635ca2-43ef-4343-b70c-8396a4a24d4c?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d1_12_q1_mech.svg">
Q1 Mechanism: Quota Search, Node Cost Gate & Deterministic Split
</image>

<image source="notion-file-block://44695647-fb2a-81f1-bfc3-e9c7d9e58edd/39497988-b8dd-4aaf-884a-4be5ebc14e55?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d1_13_q2_problem.svg">
Problem 2: Split GEMMs & Premature DDP Bucket Reduction
</image>

<image source="notion-file-block://44695647-fb2a-8174-baa3-db2946eb07b7/1afb592a-2ca7-4bcf-97ce-8a7afdbd219f?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d1_14_q2_straw.svg">
Q2 Strawmen: Sync Slot Transfers vs Unpatched DDP Hook
</image>

<image source="notion-file-block://44695647-fb2a-816b-9e3e-cab4966300f0/98220e6f-7c89-4bd8-9559-16dde0ac80df?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d1_15_q2_mech.svg">
Q2 Mechanism: 2-Segment GEMM, Async P2P & DDP Grad-Ready Deferral
</image>

<image source="notion-file-block://44695647-fb2a-81c3-8791-db483da5a587/ba0c3e93-2e97-4561-aabb-dd2e8c2c3caf?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d1_16_q3_problem.svg">
Problem 3: 1F1B & Recompute Overwrite Slots Before Backward
</image>

<image source="notion-file-block://44695647-fb2a-81f1-a3f0-e4f035f0892d/fc808a00-ce00-410f-b83c-e7eecab2c10a?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d1_17_q3_mech.svg">
Q3 Mechanism: Placement Modes & Backward Slot Restore
</image>

<image source="notion-file-block://44695647-fb2a-81c4-86dd-e72c5718b7fe/94ea555e-ab65-43b3-a08a-ca6f62b97071?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d1_18_together.svg">
End-to-End Step Timeline: Plan, Push, Fused GEMM, Return, DDP
</image>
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
