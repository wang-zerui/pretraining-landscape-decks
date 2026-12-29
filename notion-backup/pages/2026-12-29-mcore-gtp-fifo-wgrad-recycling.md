# Bounded FIFO wgrad finalize queue & symmetric buffer recycling (GTP)

URL: https://app.notion.com/p/44595647fb2a813fa887e6f4fe276930?pvs=204

Here is the result of "fetch" for the Page with URL https://app.notion.com/p/44595647fb2a813fa887e6f4fe276930 as of 2026-12-29T18:24:45.986Z:
<page url="https://app.notion.com/p/44595647fb2a813fa887e6f4fe276930">
<ancestor-path>
<parent-data-source url="collection://ca8e198a-c473-4a1e-9548-62b56f47ff92" name="🏗️ Industrial Pretraining Architecture & Infra Tech Landscape (2026)"/>
<ancestor-2-database url="https://app.notion.com/p/76eec04f21284f68b8fa4d54ff512573" title=""/>
</ancestor-path>
<properties>
{"Category":"Comm/Compute Overlap","Core Mechanism":"Replaces lag-1 wgrad finalize draining in Megatron-LM Generalized Tensor Parallelism (GTP) with a per-chain bounded FIFO queue (\\_INFLIGHT\\_WGRAD\\_RS\\[chain\\_id\\]) and a shape-aware \\_max\\_inflight\\_wgrad\\_rs() gate: dense chains in eager or \\_FULL\\_ITERATION CUDA graphs keep wgrad\\_finalize\\_depth=4 in flight, eager grouped MoE defaults to grouped\\_wgrad\\_finalize\\_depth=1 (opt-in >1), and partial per-layer CUDA graphs / graphed grouped chains remain pinned to 1. Under --gtp-remat-nccl-ub, \\_recycle\\_inflight\\_symm\\_wgrad\\_buf() avoids blocking queue drains when symmetric\\_wgrad\\_pool.has\\_free(...) is False by scanning \\_INFLIGHT\\_WGRAD\\_RS for a completed single-weight RS (param\\_numel == target\\_numel, matching dtype and group, \\_rs\\_completion\\_recorded == True, halting if param\\_numel > target\\_numel) and releasing its buffer guarded by ready\\_event=[param.rs](http://param.rs)\\_event. \\_schedule\\_drain\\_at\\_backward\\_end() attaches a GraphTask queue\\_callback so queued RS entries drain before DDP register\\_grad\\_ready while supporting nested/overlapping backwards, and \\_finalize\\_pending\\_wgrad\\_rs uses torch.<i>foreach\\_add</i> for batched routed accumulation.","Granularity":"Technique","Impact / Measured Results":"On 64 nodes / 256 GB300 GPUs (NT4-Ultra-proxy, MBS=1, GBS=256, seq\\_len=8192, EP=64, GTP=64, EGTP=4, MXFP8, --attention-backend fused, eager + fine-grained activation offload, steady-state iters 10-25): dense\\_only (4, 1) (PR #7083 default) cuts step time from 2921.80 ms to 2893.85 ms (-27.95 ms / +0.97% throughput, eliminating spikes) at +0.19 GiB Max Alloc (201,637.35 vs 201,438.85 MB) and +0.02 GiB Total Device (228,967.12 vs 228,947.12 MB). Setting both (2, 2) reaches 2888.12 ms (-33.68 ms / +1.17%), so dense\\_only (4, 1) captures \\~83% (derived: 27.95 / 33.68) of the speedup while avoiding the +2.81 GiB alloc / +3.11 GiB device HBM cost of moe\\_only (1, 2). A deterministic 10-iter depth sweep (\\{1,2,4,8,16\\}) with both chains queued grows Max Alloc from 201,953.04 MB (d=1) to 238,657.10 MB (d=16, +35.84 GiB, where dense increment flattens to +0 MB at d=16 while MoE grows linearly) with 100% bitwise-exact convergence (iter 10 lm\\_loss=8.255958E+00, grad\\_norm=2.365). NOT disclosed: isolated wgrad RS stall time vs total step time, end-to-end full\\_iteration CUDA graph speedup, or multi-node runs with grouped\\_wgrad\\_finalize\\_depth > 2 on sparser MoE setups.","Layer":"Training Infra","Maturity":"Open-source available","Reference":"https://github.com/NVIDIA/Megatron-LM/pull/7083","Source":["Megatron-LM / MCore"],"Technique":"Bounded FIFO wgrad finalize queue & symmetric buffer recycling (GTP)","url":"https://app.notion.com/p/44595647fb2a813fa887e6f4fe276930"}
</properties>
<iconMetadata>null</iconMetadata>
<content>
## Core idea

In Megatron-LM Generalized Tensor Parallelism (<code>GTP</code>, [generalized\_tensor\_parallelism.py](https://github.com/NVIDIA/Megatron-LM/blob/main/megatron/core/tensor_parallel/generalized_tensor_parallelism.py)), weight-gradient (<code>wgrad</code>) reduce-scatters (<code>RS</code>) across the GTP group were previously drained with lag 1 (<code>_drain_wgrad_reduce_scatters</code> at the very next wgrad weight), leaving only a single downstream GEMM to hide inter-node RDMA RS latency. Meanwhile, naively deepening the queue across all layer types causes linear HBM growth in grouped MoE layers (<code>egtp_fc1</code>, <code>egtp_fc2</code>), because every transformer block shares identical expert tensor shapes.

PR #7083 introduces a shape-aware bounded FIFO wgrad finalize architecture across three mechanisms:

1. <b>Per-chain bounded FIFO queue (</b><b><code>_INFLIGHT_WGRAD_RS[chain_id]</code></b><b>)</b>: Controlled by <code>_max_inflight_wgrad_rs()</code>, non-grouped dense backward chains (<code>fc2 -> fc1 -> proj -> qkv</code>, 4 distinct shapes per block) keep up to <code>GTP_CONFIG.wgrad_finalize_depth</code> (default <code>4</code>) RS handles in flight across both eager execution and <code>_FULL_ITERATION</code> CUDA graphs. Eager grouped MoE chains default to <code>GTP_CONFIG.grouped_wgrad_finalize_depth = 1</code> (opt-in <code>>1</code>), while partial per-layer CUDA graphs and graphed grouped chains remain pinned to <code>1</code> to preserve ring-buffer safety.
2. <b>Event-guarded symmetric buffer recycling (</b><b><code>_recycle_inflight_symm_wgrad_buf</code></b><b>)</b>: Under <code>--gtp-remat-nccl-ub</code>, when <code>symmetric_wgrad_pool.has_free(...)</code> returns <code>False</code> and <code>self._wgrad_rs_handle is None</code>, GTP scans <code>_INFLIGHT_WGRAD_RS[chain_id]</code> in FIFO order for a completed single-weight entry (<code>param_numel == target_numel</code>, matching <code>dtype</code> and <code>group</code>, <code>_rs_completion_recorded == True</code>, halting if <code>param_numel > target_numel</code> to preserve pool ordering). Instead of draining the entire queue and killing depth-4 overlap, it releases only that entry's wgrad input scratch via <code>_release_wgrad_scratch(("_wgrad_input_bufs",), ready_event=param.rs_event)</code> so the next wgrad GEMM synchronizes solely on the CUDA event.
3. <b>Per-backward GraphTask scoped drain & batched accumulation</b>: <code>_schedule_drain_at_backward_end(queue, param)</code> registers a <code>torch.autograd.Variable._execution_engine.queue_callback</code> bound to the active <code>GraphTask</code> (no-op during graph capture or outside autograd) so queued RS entries drain cleanly before DDP <code>register_grad_ready</code> and across nested or overlapping backwards. Multi-weight routed leaders finalize via <code>torch._foreach_add_</code> in <code>_finalize_pending_wgrad_rs</code> to replace <code>N</code> separate <code>main_grad.add_()</code> launches with a single fused launch.

## Impact & evaluation boundaries

- <b>64-node / 256-GPU GB300 benchmark (</b><b><code>NT4-Ultra-proxy</code></b><b>, </b><b><code>MBS=1</code></b><b>, </b><b><code>GBS=256</code></b><b>, </b><b><code>seq_len=8192</code></b><b>, </b><b><code>EP=64</code></b><b>, </b><b><code>GTP=64</code></b><b>, </b><b><code>EGTP=4</code></b><b>, MXFP8, </b><b><code>--attention-backend fused</code></b><b>, eager + fine-grained activation offload, steady-state iters 10–25)</b>:
  - <code>baseline (1, 1)</code>: <code>2921.80 ms</code> step time, <code>201,438.85 MB</code> Max Alloc, <code>228,947.12 MB</code> Total Device.
  - <code>dense_only (4, 1)</code> (PR #7083 default): <code>2893.85 ms</code> (<code>-27.95 ms</code>, <code>+0.97%</code> throughput, spike-free across windows), <code>201,637.35 MB</code> Max Alloc (<code>+0.19 GiB</code>), <code>228,967.12 MB</code> Total Device (<code>+0.02 GiB</code>).
  - <code>both (2, 2)</code>: <code>2888.12 ms</code> (<code>-33.68 ms</code>, <code>+1.17%</code> throughput, spike-free), <code>204,305.80 MB</code> Max Alloc (<code>+2.80 GiB</code>), <code>232,331.12 MB</code> Total Device (<code>+3.30 GiB</code>).
  - <code>moe_only (1, 2)</code>: <code>2940.32 ms</code> (<code>+18.52 ms</code>, transient jitter), <code>204,318.85 MB</code> Max Alloc (<code>+2.81 GiB</code>), <code>232,127.12 MB</code> Total Device (<code>+3.11 GiB</code>).
  - <code>dense_only (2, 1)</code>: <code>2935.38 ms</code> (<code>+13.57 ms</code>, transient jitter; non-spike windows <code>2880-2900 ms</code>), <code>201,439.61 MB</code> Max Alloc (<code>+0.00 GiB</code>), <code>228,927.12 MB</code> Total Device (<code>-0.02 GiB</code>).
  - Derived attribution: <code>dense_only (4, 1)</code> captures \~83% (<code>27.95 / 33.68</code>) of <code>(2, 2)</code> speedup at <code>+0.19 GiB</code> alloc / <code>+0.02 GiB</code> device HBM, avoiding all <code>+2.81 GiB</code> alloc HBM caused by grouped MoE queuing.
- <b>Deterministic depth sweep (</b><b><code>{1, 2, 4, 8, 16}</code></b><b>, </b><b><code>--deterministic-mode --no-moe-router-aux-loss-fusion</code></b><b>, 10 iters, both dense & grouped queued)</b>:
  - Max Alloc scales from <code>201,953.04 MB</code> (<code>d=1</code>) -> <code>204,833.04 MB</code> (<code>d=2</code>, <code>+2.81 GiB</code>: <code>+2,400 MB</code> MoE + <code>+480 MB</code> dense) -> <code>209,833.04 MB</code> (<code>d=4</code>, <code>+7.70 GiB</code>: <code>+4,800 MB</code> MoE + <code>+200 MB</code> dense) -> <code>219,457.10 MB</code> (<code>d=8</code>, <code>+17.09 GiB</code>: <code>+9,600 MB</code> MoE + <code>+24 MB</code> dense) -> <code>238,657.10 MB</code> (<code>d=16</code>, <code>+35.84 GiB</code>: <code>+19,200 MB</code> MoE + <code>+0 MB</code> dense plateau).
  - 100% bitwise exact convergence across all depths (<code>iter 10</code>: <code>lm_loss=8.255958E+00</code>, <code>grad_norm=2.365</code>, <code>num_zeros=453209227264.0</code>, <code>params_norm=7882.931</code>).
- <b>Evaluation boundaries (NOT disclosed)</b>: isolated wgrad RS stall time vs total step time, end-to-end <code>_FULL_ITERATION</code> CUDA graph speedup numbers, and multi-node runs with <code>grouped_wgrad_finalize_depth > 2</code> on sparser MoE configurations.

## Public resources

- Primary PR: [NVIDIA/Megatron-LM#7083 — Bounded FIFO wgrad finalize queue & symmetric buffer recycling (GTP)](https://github.com/NVIDIA/Megatron-LM/pull/7083) (commit <code>1daa8df</code>, merged 2026-12-29)
- Implementation: <code>megatron/core/tensor_parallel/generalized_tensor_parallelism.py</code>
- Guide & tests: <code>docs/api-guide/core/generalized_tensor_parallel.md</code>, <code>tests/unit_tests/generalized_tensor_parallel/{test_gtp_basics.py,test_gtp_grad_correctness.py}</code>

## Relationship to existing entries

- Extends the <code>--gtp-remat-nccl-ub</code> symmetric-memory wgrad RS pool introduced in <mention url="https://app.notion.com/p/41d95647fb2a8195a14bef1b2d8bfaa5">Symmetric-memory all-gather for GTP_remat (AG input shards and gather tickets born in the NCCL-window-registered GTP pool; --gtp-remat-nccl-ub [ag] [rs])</mention> with event-guarded async buffer recycling (<code>_recycle_inflight_symm_wgrad_buf</code>) and bounded depth-4 pipelining.
- Complements <mention url="https://app.notion.com/p/40195647fb2a8114b1faf24e396b93c1">GTP sequence sharding (batch/sequence partitioning within GTP_remat weight-shard groups)</mention> on the backward wgrad communication path.
- Distinct from scheduler-level activation/comm overlap in <mention url="https://app.notion.com/p/40295647fb2a81409d33e5de548f08b0">Segment-level full recompute under EP A2A overlap (scheduler-driven replay in combined 1F1B)</mention> and outer-DP stream overlap in <mention url="https://app.notion.com/p/40d95647fb2a81dc9c5bec3a8f7f129c">DP-outer gradient-reduction overlap in Megatron-FSDP v2 (separate outer_reduction_stream for HSDP / HFSDP)</mention>.

## Research follow-ups

- [ ] Profile isolated NCCL wgrad RS stall reduction under <code>_FULL_ITERATION</code> CUDA graphs vs eager on 256-GPU GB300 runs.
- [ ] Evaluate whether an <code>rs_event</code>-guarded multi-slot MoE scratch ring can enable <code>grouped_wgrad_finalize_depth=2</code> without linear <code>+2.81 GiB</code> HBM growth.
- [ ] Benchmark <code>wgrad_finalize_depth</code> sensitivity (<code>2</code> vs <code>4</code> vs <code>6</code>) on smaller dense hidden dimensions where RDMA tail spans more than 4 GEMMs.

## Papers & slides

- GitHub deck folder: [2026-12-29-mcore-gtp-fifo-wgrad-recycling](https://github.com/wang-zerui/pretraining-landscape-decks/tree/main/decks/infra/2026-12-29-mcore-gtp-fifo-wgrad-recycling)
- Companion deck (<code>.pptx</code> and <code>.pdf</code>):

<file source="notion-file-block://44595647-fb2a-815f-b75c-cc38be482b0d/661e594d-cf08-439d-98b0-fef3d10468c6?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=2026-12-29-mcore-gtp-fifo-wgrad-recycling.pptx" />

<pdf source="notion-file-block://44595647-fb2a-814e-a205-c117dc147314/6a64e88b-c330-42db-a351-33a552c940ce?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=2026-12-29-mcore-gtp-fifo-wgrad-recycling.pdf" />

### Slide architecture & mechanism figures

<image source="notion-file-block://44595647-fb2a-814d-99ab-db2327bc70af/9c40391d-20a2-4e7d-ac68-c1c14407c19e?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d1_01_hook_gtp.svg">
GTP Backward on 1 GPU (GTP=64)
</image>

<image source="notion-file-block://44595647-fb2a-81b2-8908-d7d42e59cdad/c5046ae7-e18d-4583-9690-46feab976c1b?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d1_02_bg_toy.svg">
Dense Chain (Heterogeneous Shapes) vs Grouped MoE (Uniform Shapes)
</image>

<image source="notion-file-block://44595647-fb2a-81a0-8e3a-e9dea20940ab/67d63e8c-9822-4acf-9ee4-7ab29fe66a39?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d1_03_bg_lag1.svg">
Lag-1 Queue Semantics (Existing)
</image>

<image source="notion-file-block://44595647-fb2a-812d-b154-e97dcf36bd4f/b2f01031-621f-4173-9cd3-d0a6e58f3db3?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d1_04_suitor_uniform.svg">
Suitor 1: Uniform Depth Across Chains
</image>

<image source="notion-file-block://44595647-fb2a-816e-9bb6-dadc0be55145/0d6fe132-ca84-4289-bbdc-198b8defb371?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d1_05_suitor_no_recycle.svg">
Suitor 2: Queue Without Recycling
</image>

<image source="notion-file-block://44595647-fb2a-8147-a8a0-d152699874c1/5b6c5faa-3251-45e1-a35c-c9c41d8d8ae4?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d1_06_villain.svg">
Structural Culprit: Uniform Lag-1 Drain + Blind Pool Checkout
</image>

<image source="notion-file-block://44595647-fb2a-81ef-aaf6-f37bc5d81d2a/455ee167-b17e-4e28-b04f-ee773232a944?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d1_07_dark_dilemma.svg">
Design Dilemma: Lag-1 Fence vs Uniform Deepening
</image>

<image source="notion-file-block://44595647-fb2a-8161-a059-d58997d62eed/1d201ff3-d5e8-4abf-9697-0945dae51db2?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d1_08_insight.svg">
Core Insight: Shape-Aware Policy
</image>

<image source="notion-file-block://44595647-fb2a-81e1-9455-c09afa4f1493/dc6f68fd-b8eb-4958-8a02-bdbf8d91026f?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d1_09_overview.svg">
GTP Shape-Aware Wgrad Overlap Architecture
</image>

<image source="notion-file-block://44595647-fb2a-81d8-97cc-fc0a0c688fb5/c2801fa6-911a-4cd0-855b-01d2242f6dd6?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d1_10_q1_problem.svg">
Problem 1: Dense Backward Timeline Under Lag-1 Finalize
</image>

<image source="notion-file-block://44595647-fb2a-8164-89f5-dbc358487d83/7be3081a-e58d-4752-bc56-69d742e093fc?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d1_11_q1_straw.svg">
Q1 Strawmen: Unbounded Queue vs Uniform Depth 2
</image>

<image source="notion-file-block://44595647-fb2a-81be-b205-e22b02ef08e3/70605197-d56d-4072-b6a4-57528a89ad35?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d1_12_q1_mech_s3.svg">
Q1 Mechanism: Bounded FIFO Queue \_INFLIGHT\_WGRAD\_RS\[dense\]
</image>

<image source="notion-file-block://44595647-fb2a-8153-9658-f6273e487bb1/e62a2597-ab7d-4e89-aa57-8baaa39ca50f?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d1_13_q2_problem.svg">
Problem 2: Full symm\_pool Blocks Depth-4 Overlap
</image>

<image source="notion-file-block://44595647-fb2a-81b0-8d0a-c9f336f87578/856f5a8f-02e8-45fc-a2a6-bf790216755a?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d1_14_q2_straw.svg">
Q2 Strawmen: Drain Whole Queue vs Skip Size Ordering
</image>

<image source="notion-file-block://44595647-fb2a-81a4-a8be-ff7e99fdc91d/254ce645-0cc5-4a6f-9e12-81364eeedb8e?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d1_15_q2_mech_s3.svg">
Q2 Mechanism: Event-Guarded Recycling (\_recycle\_inflight\_symm\_wgrad\_buf)
</image>

<image source="notion-file-block://44595647-fb2a-819a-90b6-efafe824f038/a13b9365-913b-4f37-8b33-dbe85b503fc6?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d1_16_q3_problem.svg">
Problem 3: Queued RS Outlives Microbatch Backward
</image>

<image source="notion-file-block://44595647-fb2a-81f3-beec-d3562f5d8c06/9be52d78-3242-4f65-ac3a-5dc074724d28?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d1_17_q3_mech_s2.svg">
Q3 Mechanism: Per-Backward Scoped Drain & Batched Expert Add
</image>

<image source="notion-file-block://44595647-fb2a-817f-9a7c-d3c2866e29fe/d4a20433-fa00-406f-a22d-1b538e9828f5?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d1_18_together.svg">
End-to-End Backward Timeline with Shape-Aware Depth-4 FIFO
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
