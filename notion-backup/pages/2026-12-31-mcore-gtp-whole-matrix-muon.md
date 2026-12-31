# Whole-matrix GTP routed-expert placement for comm-free Muon (MCore)

URL: https://app.notion.com/p/44795647fb2a8101813fc64730ed0601

Here is the result of "fetch" for the Page with URL https://app.notion.com/p/44795647fb2a8101813fc64730ed0601 as of 2026-12-31T18:27:40.625Z:
<page url="https://app.notion.com/p/44795647fb2a8101813fc64730ed0601">
<ancestor-path>
<parent-data-source url="collection://ca8e198a-c473-4a1e-9548-62b56f47ff92" name="🏗️ Industrial Pretraining Architecture & Infra Tech Landscape (2026)"/>
<ancestor-2-database url="https://app.notion.com/p/76eec04f21284f68b8fa4d54ff512573" title=""/>
</ancestor-path>
<properties>
{"Category":"Parallelism Strategy","Core Mechanism":"Adds opt-in --gtp-storage-placement=whole\\_matrix for routed-expert grouped weights via WholeMatrixPlacement in Megatron-Core (gtp\\_[placements.py](http://placements.py)). Instead of row-sharding every expert across EGTP ranks, each rank stores complete \\[m, n\\] matrices (BF16 or native MXFP8) for contiguous owned experts and (0, n) empty stubs for non-owners via one RNG-preserving all\\_to\\_all\\_single at init, skipping zero-row params in \\_get\\_param\\_groups. Forward/backward run packed plain-CUDA all\\_gather\\_into\\_tensor and stacked symmetric\\_wgrad\\_pool reduce\\_scatter\\_tensor, while shards\\_param\\_dim0=False makes LayerShardedMuon and TensorParallelMuon run Newton-Schulz locally with zero matrix exchange and bidirectional row\\_shard DCP compatibility.","Granularity":"Technique","Impact / Measured Results":"256–512× NVIDIA GB300 (55L/512E NT4-Ultra, 8K seq, native MXFP8, EP64, 16-step Muon, pre-refactor production measurements in PR #10939): at 256 GPUs (EGTP4, UB-Off), throughput 855.2 -> 929.6 TFLOP/s/GPU (+8.7%), optimizer time 935.5 -> 719.8 ms (−23.1%), peak reserved HBM 216.6 -> 165.1 GiB (−51.5 GiB / −23.8%), removing 190 -> 13 ms exposed Muon A2A (−177 ms) and shrinking step-3 allocator pool 72 -> 11 GiB for \\~3 ms AG/RS copy; at 512 GPUs (EGTP8, UB-Off), +5.1% throughput (1,027.6 peak), −18.6% opt time, −15.0% HBM. 100-step loss diff 0.000%; 2,500-step run +0.034% mean loss diff; post-refactor 256-GB300 ABBA check confirmed parity (−0.525% to +0.048%). Requires TP=ETP=PP=CP=1, eager, bias-free TE grouped experts, BF16/MXFP8.","Layer":"Training Infra","Maturity":"Open-source available","Reference":"https://github.com/NVIDIA/Megatron-LM/pull/10939","Source":["Megatron-LM / MCore"],"Technique":"Whole-matrix GTP routed-expert placement for comm-free Muon (MCore)","url":"https://app.notion.com/p/44795647fb2a8101813fc64730ed0601"}
</properties>
<iconMetadata>null</iconMetadata>
<content>
## Core idea

Under default Megatron-Core Generalized Tensor Parallelism (<code>--gtp-storage-placement=row_shard</code>), <code>EGTP_remat</code> shards every routed-expert <code>FC1</code> and <code>FC2</code> weight along rows across the EGTP group. While forward and backward overlap weight all-gathers and gradient reduce-scatters, matrix-level optimizers such as <code>LayerShardedMuon</code> and <code>TensorParallelMuon</code> require complete 2D <code>[m, n]</code> matrices for Newton-Schulz orthogonalization — forcing two exposed all-to-all exchanges during <code>optimizer.step()</code> and inflating the dual-stream allocator pool.

Megatron-LM PR #10939 introduces opt-in <code>--gtp-storage-placement=whole_matrix</code> for routed-expert grouped weights via a capability-based <code>GTPPlacement</code> abstraction (<code>WholeMatrixPlacement</code> alongside <code>RowShardPlacement</code> in <code>megatron/core/tensor_parallel/gtp_placements.py</code>):

1. <b>Expert-axis ownership & RNG-preserving init (</b><b><code>WholeMatrixPlacement.initialize_module</code></b><b>, </b><b><code>megatron/core/optimizer/__init__.py</code></b><b>)</b>: Instead of row-sharding every expert, each EGTP rank stores complete <code>[m, n]</code> matrices for contiguous owned experts <code>slice(rank * k, (rank + 1) * k)</code> (<code>k = E_local / EGTP</code>) and zero-row <code>(0, n)</code> placeholders for non-owned experts. Initialization runs standard TE row-shard initialization first (skipping symmetric AG pool allocation to avoid lazy-GC NCCL deadlocks) and redistributes into owners via one <code>all_to_all_single</code>, preserving exact <code>row_shard</code> RNG draws. <code>_get_param_groups</code> skips <code>param.numel() == 0</code> stubs so non-owned slots allocate zero optimizer state.
2. <b>Plain-CUDA packed AG & stacked symmetric RS (</b><b><code>WholeMatrixPlacement.all_gather</code></b><b>, </b><b><code>reduce_scatter</code></b><b>)</b>: Forward and backward materializations pack each rank's owned BF16 weights or native MXFP8 tensors (<code>rowwise_data</code>/<code>scale_inv</code> for forward, <code>columnwise</code> for backward) via <code>torch.cat</code> into an ordinary CUDA staging buffer (registering packed AG buffers slowed down AG) and run one <code>all_gather_into_tensor</code> + <code>_foreach_copy_</code>, preserving wire volume. Backward wgrads stack into <code>symmetric_wgrad_pool</code> when <code>--gtp-expert-remat-nccl-ub</code> is active, run one <code>reduce_scatter_tensor</code> (or <code>reduce_scatter_with_fp32_accumulation</code> all-to-all), copy into owned outputs, and release via <code>cuda.Event</code>.
3. <b>Placement-agnostic comm-free Muon & bidirectional DCP (</b><b><code>gtp_api.py</code></b><b>, </b><b><code>layer_sharded_muon.py</code></b><b>, </b><b><code>emerging_optimizers.py</code></b><b>)</b>: <code>WholeMatrixPlacement</code> sets <code>shards_param_dim0 = False</code>, so <code>_gtp_attach_attrs</code> sets <code>gtp_remat_size = 1</code> and <code>is_gtp_row_sharded(p)</code> returns <code>False</code>. Both <code>LayerShardedMuon</code> and <code>TensorParallelMuon</code> execute polar-express Newton-Schulz locally on owned weights, masters, momentum, and gradients with zero matrix exchange and zero edits to <code>mlp.py</code> or TransformerEngine. Owners save under <code>row_shard</code> global keys (<code>_fill_empty_local_shards_on_load</code> fills empty stubs on strict load), enabling bidirectional <code>whole_matrix &lt;-&gt; row_shard</code> DCP resume.

## Impact & evaluation boundaries

- <b>256–512× NVIDIA GB300 production measurements (55-layer / 512-expert NT4-Ultra, 8K seq, </b><b><code>H=10,240</code></b><b>, native MXFP8, </b><b><code>EP64</code></b><b>, 16-step polar-express Muon, steps 21–60 median; labeled pre-refactor in PR #10939)</b>:
  - <b>256 GPUs (</b><b><code>EP64 EGTP4 DP1</code></b><b>, GBS 256), Expert-UB Off</b>: Throughput <code>855.2 -> 929.6</code> TFLOP/s/GPU (<b>+8.7%</b>); optimizer time <code>935.5 -> 719.8 ms</code> (<b>−23.1%</b>); rank-0 peak reserved HBM <code>216.6 -> 165.1 GiB</code> (<b>−51.5 GiB / −23.8%</b>).
  - <b>256 GPUs (</b><b><code>EP64 EGTP4 DP1</code></b><b>, GBS 256), Expert-UB On</b>: Throughput <code>847.9 -> 909.4</code> TFLOP/s/GPU (<b>+7.2%</b>); optimizer time <code>926.9 -> 711.9 ms</code> (<b>−23.2%</b>); peak reserved HBM <code>213.5 -> 164.1 GiB</code> (<b>−49.3 GiB / −23.1%</b>).
  - <b>512 GPUs (</b><b><code>EP64 EGTP8 DP1</code></b><b>, GBS 512)</b>: UB-Off <code>977.4 -> 1,027.6</code> TFLOP/s/GPU (<b>+5.1%</b>), opt <code>561.4 -> 456.7 ms</code> (<b>−18.6%</b>), HBM <code>170.3 -> 144.7 GiB</code> (<b>−15.0%</b>); UB-On <code>976.8 -> 1,019.7</code> TFLOP/s/GPU (<b>+4.4%</b>), opt <code>560.3 -> 456.2 ms</code> (<b>−18.6%</b>), HBM <code>168.3 -> 144.3 GiB</code> (<b>−14.3%</b>).
  - <b>512 GPUs (</b><b><code>EP64 EGTP4 DP2</code></b><b>, GBS 512)</b>: UB-Off <code>986.6 -> 1,016.7</code> TFLOP/s/GPU (<b>+3.1%</b>), opt <code>530.9 -> 459.8 ms</code> (<b>−13.4%</b>), HBM <code>174.1 -> 148.0 GiB</code> (<b>−15.0%</b>); UB-On <code>977.8 -> 998.4</code> TFLOP/s/GPU (<b>+2.1%</b>), opt <code>533.3 -> 459.2 ms</code> (<b>−13.9%</b>), HBM <code>170.6 -> 146.3 GiB</code> (<b>−14.3%</b>).
  - <b>Mechanism breakdown (256 GPUs)</b>: Eliminates exposed expert Muon all-to-all stalls (<code>190 -> 13 ms</code>, <code>−177 ms/step</code>) while packed AG / stacked RS copies add <code>~3 ms</code> (<code>0.13%</code> of step); step-3 expert-Muon allocator pool drops <code>72 -> 11 GiB</code>.
- <b>Numerical & convergence parity</b>: <code>126,720 / 126,720</code> step-1 pre-clipping gradient blocks match identically across layouts; under canonical global grad-norm ordering, <code>100 / 100</code> steps match (<code>0.000%</code> loss diff). A 2,500-step real-data run (5.24B tokens/layout, 256 GPUs) completed with zero NaN/skipped steps and <code>+0.034%</code> last-250 mean loss difference (<code>1.9276 -> 1.9283</code>).
- <b>Evaluation boundaries & scope limits</b>: The 6-arm 256–512 GB300 throughput/HBM table is explicitly pre-refactor; a post-refactor matched 256-GB300 ABBA upstream-integration check (eager MXFP8, <code>EP64/GTP64/EGTP4</code>) verified timing parity across all 4 <code>(row_shard | whole_matrix) × (UB off | on)</code> arms (<code>−0.525%</code> to <code>+0.048%</code>) with identical peak allocated bytes. Currently supports routed-expert grouped weights only (dense GTP stays <code>row_shard</code>), <code>TP=ETP=PP=CP=1</code>, eager execution (no CUDA graphs), bias-free TE grouped experts, BF16 or native MXFP8 (no NVFP4), and <code>num_moe_experts % (EP * EGTP) == 0</code>.

## Public resources

- Primary PR: [NVIDIA/Megatron-LM#10939 — Add whole\_matrix GTP routed-expert placement for comm-free Muon step](https://github.com/NVIDIA/Megatron-LM/pull/10939) (commit <code>9df4f8d</code>, merged 2026-12-31)
- Documentation: <code>docs/api-guide/core/generalized_tensor_parallel.md</code> (§3.9 Whole-matrix expert placement)
- Implementation: <code>megatron/core/tensor_parallel/{gtp_placements.py,gtp_api.py,generalized_tensor_parallelism.py,layers.py}</code>, <code>megatron/core/optimizer/{layer_sharded_muon.py,emerging_optimizers.py,__init__.py}</code>, <code>megatron/core/transformer/transformer_config.py</code>, <code>megatron/training/arguments.py</code>

## Relationship to existing entries

- Extends the Megatron-Core GTP family alongside <mention url="https://app.notion.com/p/44595647fb2a813fa887e6f4fe276930">Bounded FIFO wgrad finalize queue & symmetric buffer recycling (GTP)</mention>, <mention url="https://app.notion.com/p/41d95647fb2a8195a14bef1b2d8bfaa5">Symmetric-memory all-gather for GTP_remat (AG input shards and gather tickets born in the NCCL-window-registered GTP pool; --gtp-remat-nccl-ub [ag] [rs])</mention>, and <mention url="https://app.notion.com/p/40195647fb2a8114b1faf24e396b93c1">GTP sequence sharding (batch/sequence partitioning within GTP_remat weight-shard groups)</mention> by adding an expert-axis placement option (<code>WholeMatrixPlacement</code>).
- Directly pairs with <mention url="https://app.notion.com/p/40195647fb2a8194a904e57b92268455">Shape-batched, chunk-streamed Newton-Schulz for MoE experts (LayerShardedMuon local NS)</mention> and complements owner-compute orthogonalization in <mention url="https://app.notion.com/p/40095647fb2a812aa9c2d025cc885707">FsdpMuon: Muon with sharded momentum and owner-compute orthogonalization (Megatron-FSDP v2)</mention> by eliminating expert Muon all-to-all across EGTP ranks.

## Research follow-ups

- [ ] Re-measure end-to-end GB300 throughput and peak reserved HBM post-refactor to confirm parity with the pre-refactor +8.7% / −51.5 GiB production table.
- [ ] Extend <code>WholeMatrixPlacement</code> support to dense GTP weights, <code>TP / ETP / PP / CP &gt; 1</code>, CUDA graph capture, and NVFP4 parameters.
- [ ] Evaluate whether <code>whole_matrix</code> interacts cleanly with dynamic expert replication / virtual experts when <code>E % (EP * EGTP) != 0</code>.

## Papers & slides

- GitHub deck folder: [2026-12-31-mcore-gtp-whole-matrix-muon](https://github.com/wang-zerui/pretraining-landscape-decks/tree/main/decks/infra/2026-12-31-mcore-gtp-whole-matrix-muon)
- Companion deck (<code>.pptx</code> and <code>.pdf</code>):

<file source="notion-file-block://44795647-fb2a-818c-8c46-c4dfa816d290/5199d33d-49e1-4659-a4f2-ac3e7d47bbed?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=2026-12-31-mcore-gtp-whole-matrix-muon.pptx" />

<pdf source="notion-file-block://44795647-fb2a-81c5-b299-e6a43c089927/751da406-bfe8-487d-b228-8d06b8d1b626?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=2026-12-31-mcore-gtp-whole-matrix-muon.pdf" />

### Slide architecture & mechanism figures

<image source="notion-file-block://44795647-fb2a-811b-94a9-d0a46790ed59/70c7e6a3-0cc9-4db9-b30a-1028744959c4?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d1_01_hook.svg">
EGTP Row-Shard vs. Muon Step Hook
</image>

<image source="notion-file-block://44795647-fb2a-819a-a1ac-dd5a1d21f8d5/bd2cd3d0-f501-4354-bae5-4141364529c6?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d1_02_bg_toy.svg">
Running Example: 4 EGTP Ranks Sharing 8 EP-Local Experts
</image>

<image source="notion-file-block://44795647-fb2a-814d-838a-e920bc7758b7/42f9500d-cf23-4afd-b9d8-e1ba526492e0?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d1_03_bg_baseline.svg">
Baseline row\_shard GTP + LayerShardedMuon Dataflow
</image>

<image source="notion-file-block://44795647-fb2a-81c2-972e-e62cd67f99ac/02e61a32-7ed6-4829-96d2-4fc70767e356?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d1_04_suitor_rowshard.svg">
Suitor 1: row\_shard + Muon Exchange
</image>

<image source="notion-file-block://44795647-fb2a-8148-a2f8-c32a312ea879/827bd0c1-3c63-434a-8233-d5858fec6640?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d1_05_suitor_no_egtp.svg">
Suitor 2: Drop EGTP (EGTP = 1)
</image>

<image source="notion-file-block://44795647-fb2a-81e8-865e-f0d6eef50796/27b04029-f897-462a-aa11-0a8d6b99c72b?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d1_06_villain.svg">
Structural Culprit: Per-Expert Row Sharding Splits Every 2D Matrix
</image>

<image source="notion-file-block://44795647-fb2a-817a-8047-fab70584fa3c/0c30760d-e202-43ca-80aa-7d01d296f787?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d1_07_dark_dilemma.svg">
Design Dilemma: Keep Row Sharding vs. Drop EGTP
</image>

<image source="notion-file-block://44795647-fb2a-81f1-9e7a-f47ed1a74e3c/c71715ae-639d-4202-b43a-0a56792b8660?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d1_08_insight.svg">
Insight: Expert-Axis Whole-Matrix Ownership
</image>

<image source="notion-file-block://44795647-fb2a-812d-93e9-e47ae1a77601/e4c17596-7ce6-405e-a099-4dcf32c41434?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d1_09_overview.svg">
GTPPlacement Contract Overview in Megatron-Core
</image>

<image source="notion-file-block://44795647-fb2a-81f5-8377-f7e1d7372a39/8959f0d9-85c1-4e25-8943-42caf9c279a1?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d1_10_q1_problem.svg">
Quest 1 Problem: Per-Rank Init RNG Drift & Non-Owned Stubs
</image>

<image source="notion-file-block://44795647-fb2a-8144-8fed-e28bb4878221/3c396dcb-353f-4b71-9599-f2ec4681ceb6?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d1_11_q1_mech.svg">
Quest 1 Mechanism: Preserve RNG via A2A & Empty Shards
</image>

<image source="notion-file-block://44795647-fb2a-814b-9e88-edecdff81b5c/ff316011-7a0f-4fc3-ab33-2be5f00eb29f?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d1_12_q2_problem.svg">
Quest 2 Problem: Symmetric AG Slowdown & Per-Weight Symm Pools
</image>

<image source="notion-file-block://44795647-fb2a-8114-a453-e1d4e958d697/c35f02bd-4cf3-43e0-ae0b-45db38b3cbdb?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d1_13_q2_mech.svg">
Quest 2 Mechanism: Packed Plain-CUDA AG + Stacked Symmetric RS
</image>

<image source="notion-file-block://44795647-fb2a-81b3-a212-d4313ea4dc63/72ffd82c-914b-4fc2-82a0-37842448b93e?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d1_14a_q3_problem.svg">
Quest 3 Problem: Muon & DCP Row-Shard Assumptions
</image>

<image source="notion-file-block://44795647-fb2a-812d-a04f-ce0b34751993/6938e2df-76ef-4147-bfec-005163334cfc?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d1_14_q3_mech.svg">
Quest 3 Mechanism: Placement Flags & Bidirectional DCP
</image>

<image source="notion-file-block://44795647-fb2a-811a-90fb-e84df30c16fb/a7e23271-253f-447a-8c3d-bfdf289b5d75?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d1_15_together.svg">
End-to-End Step Timeline with whole\_matrix on Rank 0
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
