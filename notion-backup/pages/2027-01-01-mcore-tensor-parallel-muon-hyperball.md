# Tensor-parallel Muon Hyperball optimizers (MCore MuonH & MuonHT)

URL: https://app.notion.com/p/44895647fb2a81e68b3cee049a70057a

Here is the result of "fetch" for the Page with URL https://app.notion.com/p/44895647fb2a81e68b3cee049a70057a as of 2027-01-01T18:36:52.394Z:
<page url="https://app.notion.com/p/44895647fb2a81e68b3cee049a70057a">
<ancestor-path>
<parent-data-source url="collection://ca8e198a-c473-4a1e-9548-62b56f47ff92" name="🏗️ Industrial Pretraining Architecture & Infra Tech Landscape (2026)"/>
<ancestor-2-database url="https://app.notion.com/p/76eec04f21284f68b8fa4d54ff512573" title=""/>
</ancestor-path>
<properties>
{"Category":"Optimizer & Stability","Core Mechanism":"Adds TensorParallelMuonH (--optimizer muon\\_h) and TensorParallelMuonHT (--optimizer muon\\_ht) in megatron/core/optimizer/emerging\\_[optimizers.py](http://optimizers.py) with MuonHFloat16Optimizer/MuonHFP32Optimizer and CUDA-graph wrappers, plus model-side fan-in radius initialization in muon\\_h\\_[initialization.py](http://initialization.py) (--muon-h-radius, --muon-h-eps 1e-15, weight\\_decay=0 enforced at init and step). In megatron/core/tensor\\_parallel/[utils.py](http://utils.py), get\\_parameter\\_shard\\_groups selects only unique shard axes (tp/expt\\_tp and gtp\\_remat/expt\\_gtp\\_remat when distinct, excluding DP replicas and staging CPU scalars to CUDA for NCCL), and logical\\_frobenius\\_inner\\_product slices \\_unpadded\\_rows (trimming GTP pad\\_length) to accumulate exact global FP32 norms and inner products across distributed shards. Pre/post update hooks normalize Newton-Schulz outputs and retract updated weights onto radius R using torch.where(norm \\< eps, ...) with zero per-step .item() host syncs, while MuonHT temporarily projects gradients to the sphere tangent plane (G - (\\<W,G>\\_F/\\<W,W>\\_F)\\*W) before momentum and restores param.grad in a finally block; per-parameter radii stay ephemerally in \\_hyperball\\_radii (outside DCP checkpoints) and clear on load\\_state\\_dict() and reload\\_model\\_params().","Granularity":"Technique","Impact / Measured Results":"GPU throughput, step-time overhead, and training loss convergence curves are NOT measured yet in NVIDIA/Megatron-LM#6422. Validation covers Emerging Optimizers v0.5.0 CPU smoke tests (18 listed unit checks spanning sampled N(0,1/fan\\_in) and fixed radii, MuonH and MuonHT, zero-norm eps handling, unsharded and CPU-NCCL sharded execution, perform\\_initialization=False, model-only reload, 4-rank Gloo TP x GTP parity against unsharded reference, and bit-exact replay determinism), lint/determinism/byte-compile gates, and 48 advisory mypy diagnostics; GitHub CI covers CUDA tests. Requires explicit ProcessGroupCollection (raises ValueError if pg\\_collection is None) and weight\\_decay=0.","Layer":"Training Infra","Maturity":"Open-source available","Reference":"https://github.com/NVIDIA/Megatron-LM/pull/6422","Source":["Megatron-LM / MCore"],"Technique":"Tensor-parallel Muon Hyperball optimizers (MCore MuonH & MuonHT)","url":"https://app.notion.com/p/44895647fb2a81e68b3cee049a70057a"}
</properties>
<iconMetadata>null</iconMetadata>
<content>
## Core idea

Hyperball Muon constrains each 2-D matrix weight <code>W</code> to evolve on a fixed Frobenius sphere (<code>||W||_F = R</code>), preventing unbounded radial norm drift without decoupled weight decay. Naive integration into distributed Megatron-Core breaks on sharded matrices because weights are partitioned across <code>TP × GTP</code> (<code>gtp_remat</code>) with trailing <code>pad_length</code> rows on uneven ranks, while DP replicas hold identical logical parameters that must not be double-counted.

Megatron-LM PR <code>#6422</code> (commit <code>c9d5410</code>, merged 2026-12-29) integrates <code>TensorParallelMuonH</code> (<code>--optimizer muon_h</code>) and <code>TensorParallelMuonHT</code> (<code>--optimizer muon_ht</code>) with three distributed building blocks:

1. <b>Shard-exact FP32 inner products (</b><b><code>megatron/core/tensor_parallel/utils.py</code></b><b>)</b>: <code>get_parameter_shard_groups</code> resolves only the unique shard axes for a parameter (<code>tp</code> or <code>expt_tp</code> when <code>tensor_model_parallel</code> is true, plus <code>gtp_remat</code> or <code>expt_gtp_remat</code> when distinct—never DP replicas, and checking TransformerEngine's <code>tp_partition_dim</code> flag so <code>partition_dim=None</code> replicas are not summed twice). <code>logical_frobenius_inner_product</code> trims trailing GTP padding via <code>_unpadded_rows</code> (<code>pad_length</code>), accumulates FP32 local dot products, stages CPU-resident scalars to CUDA when reducing over NCCL groups, and sequentially all-reduces over those groups to match unsharded <code>||W||_F</code> and <code><W, G>_F</code>.
2. <b>Tangent projection & zero-sync retraction (</b><b><code>megatron/core/optimizer/emerging_optimizers.py</code></b><b>)</b>: Both <code>MuonH</code> and <code>MuonHT</code> enforce <code>weight_decay=0</code> at init and on every <code>step()</code>. Before momentum and Newton-Schulz orthogonalization, <code>TensorParallelMuonHT.step()</code> computes <code>G_tangent = G - (<W, G>_F / <W, W>_F) * W</code> on unpadded rows and restores the original <code>param.grad</code> in a <code>finally</code> block. <code>pre_weight_update_fn_inplace</code> scales <code>U_t</code> to <code>R * Normalize(U_t)</code> and <code>post_weight_update_fn_inplace</code> retracts <code>W_{t+1} = R * Normalize(W_t - lr * R * Normalize(U_t))</code>, masking <code>[rows:]</code> padding to zero and guarding <code>norm < --muon-h-eps</code> (default <code>1e-15</code>) via <code>torch.where</code> with zero per-step <code>.item()</code> host synchronizations.
3. <b>Ephemeral radius lifecycle & explicit process groups (</b><b><code>megatron/core/muon_h_initialization.py</code></b><b>, </b><b><code>layer_wise_optimizer.py</code></b><b>)</b>: Model-side <code>initialize_muon_h_parameters</code> initializes Muon matrices from <code>N(0, 1/fan_in)</code> (or rescales existing weights to <code>--muon-h-radius</code> when explicitly given) and syncs <code>_high_precision_init_val</code>. Per-parameter target radii are lazily discovered into an ephemeral <code>self._hyperball_radii</code> map (outside DCP checkpoints) and cleared on <code>load_state_dict()</code> plus <code>MuonHFloat16Optimizer.reload_model_params()</code> and <code>MuonHFP32Optimizer.reload_model_params()</code> so model-only reloads and topology reshards recompute <code>R</code> cleanly from restored weights. Both classes require explicit <code>ProcessGroupCollection</code> (<code>ValueError</code> if <code>pg_collection is None</code>).

## Impact & evaluation boundaries

- <b>Training throughput & convergence status</b>: <b>NOT measured yet</b> in <code>NVIDIA/Megatron-LM#6422</code> — GPU step-time overhead, scaling curves, and pretraining loss trajectories are not reported in the PR.
- <b>CPU smoke tests & numerical invariants</b>: Passed Emerging Optimizers <code>v0.5.0</code> CPU smoke suite covering <b>18 listed unit checks</b>: sampled <code>N(0, 1/fan_in)</code> and fixed-radius initialization, <code>MuonH</code> and <code>MuonHT</code> updates, zero-norm <code>--muon-h-eps</code> safety, unsharded and CPU-NCCL sharded helpers, <code>perform_initialization=False</code> preservation, model-only <code>reload_model_params</code> cache invalidation, <b>4-rank Gloo TP × GTP parity</b> against an unsharded single-rank reference, and bit-exact replay determinism.
- <b>CI & static checks</b>: PR metadata reports lint, determinism, and byte-compile checks passing, <code>48</code> advisory mypy diagnostics, and GitHub CI running CUDA tests.

## Public resources

- Primary PR: [NVIDIA/Megatron-LM#6422 — Add MuonH and MuonHT Hyperball optimizers](https://github.com/NVIDIA/Megatron-LM/pull/6422) (commit <code>c9d5410</code>, merged 2026-12-29)
- Implementation: <code>megatron/core/muon_h_initialization.py</code>, <code>megatron/core/optimizer/emerging_optimizers.py</code> (<code>TensorParallelMuonH</code>, <code>TensorParallelMuonHT</code>, <code>MuonHFloat16Optimizer</code>, <code>MuonHFP32Optimizer</code>), <code>megatron/core/tensor_parallel/utils.py</code> (<code>logical_frobenius_norm</code>, <code>logical_frobenius_inner_product</code>, <code>get_parameter_shard_groups</code>), <code>megatron/core/optimizer/layer_wise_optimizer.py</code> (<code>_GraphedMuonHFloat16Optimizer</code>), <code>megatron/core/optimizer/optimizer_config.py</code>, <code>megatron/training/arguments.py</code>

## Relationship to existing entries

- Builds directly on <mention url="https://app.notion.com/p/44795647fb2a8101813fc64730ed0601">Whole-matrix GTP routed-expert placement for comm-free Muon (MCore)</mention> (<code>gtp_remat</code> / <code>expt_gtp_remat</code>) by handling its cartesian <code>TP × GTP</code> layout and <code>pad_length</code> row padding inside distributed Frobenius inner products.
- Extends MCore's Muon optimizer ecosystem alongside <mention url="https://app.notion.com/p/40095647fb2a812aa9c2d025cc885707">FsdpMuon: Muon with sharded momentum and owner-compute orthogonalization (Megatron-FSDP v2)</mention>, <mention url="https://app.notion.com/p/40195647fb2a8194a904e57b92268455">Shape-batched, chunk-streamed Newton-Schulz for MoE experts (LayerShardedMuon local NS)</mention>, <mention url="https://app.notion.com/p/63cf5bee70464919acbac2e6ed917cdd">MuonClip (Muon + QK-Clip)</mention>, and <mention url="https://app.notion.com/p/40a95647fb2a81338bd2fd68b40814af">Fixed-work-seeded DistMuon chunk placement (one LPT ledger over Owned/Shard/BlockShard Newton-Schulz chunks)</mention>.

## Research follow-ups

- [ ] Benchmark multi-GPU training throughput and per-step overhead of the extra <code>tp</code>/<code>gtp_remat</code> scalar all-reduces on 8B–MoE configs (<code>muon_h</code> vs <code>muon_ht</code> vs baseline <code>muon</code>).
- [ ] Run multi-billion-token pretraining ablations comparing Muon Hyperball (<code>N(0, 1/fan_in)</code> vs fixed <code>--muon-h-radius</code>) against decoupled weight decay and QK-Clip.
- [ ] Verify CUDA graph capture (<code>_GraphedMuonHFloat16Optimizer</code>) across multi-node PP+EP+GTP schedules.

## Papers & slides

- GitHub deck folder: [2027-01-01-mcore-tensor-parallel-muon-hyperball](https://github.com/wang-zerui/pretraining-landscape-decks/tree/main/decks/infra/2027-01-01-mcore-tensor-parallel-muon-hyperball)
- Companion deck (<code>.pptx</code> and <code>.pdf</code>):

<file source="notion-file-block://44895647-fb2a-81ac-9f3c-d5f98a3085d3/0811ea36-3d67-4bb5-a4f0-6d9aeb14cd81?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=2027-01-01-mcore-tensor-parallel-muon-hyperball.pptx" />

<pdf source="notion-file-block://44895647-fb2a-81ca-902c-c18b658c8f7c/378f9421-50cd-43dc-a958-c2e4717d1ecd?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=2027-01-01-mcore-tensor-parallel-muon-hyperball.pdf" />

### Slide architecture & mechanism figures

<image source="notion-file-block://44895647-fb2a-81fb-a0ab-e06dc4af52e4/9601ce3d-0151-44ba-b567-5c3eeac0f5e1?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=m2_01_hook.svg">
Hyperball Sphere vs. TP x GTP Sharding Hook
</image>

<image source="notion-file-block://44895647-fb2a-8143-81ef-df5700a0fb03/9b384bcb-3e22-44c1-ae00-16925f62e006?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=m2_02_bg_toy.svg">
Running Toy: 6x4 Logical Weight W on TP=2 x GTP=2 (+ DP=2)
</image>

<image source="notion-file-block://44895647-fb2a-819d-bab8-e3bc1571aaee/9a1a3d3c-f48c-49a5-a293-a2d08fa3ed14?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=m2_03_bg_baseline.svg">
Baseline TensorParallelMuon Unconstrained Step
</image>

<image source="notion-file-block://44895647-fb2a-812a-8612-fb3ee7d1b6ce/f49e5627-1234-4b9f-973c-a9e990674bfa?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=m2_04_suitor_local.svg">
Suitor 1: Local Shard Norm Normalization Breaks TP/GTP Invariance
</image>

<image source="notion-file-block://44895647-fb2a-8120-9710-d5a5943fb76a/dcea837a-cf0f-4290-8086-113519b09fd9?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=m2_05_suitor_ckpt.svg">
Suitor 2: Persistent Radius State Fails Model-Only Reload and DCP Resharding
</image>

<image source="notion-file-block://44895647-fb2a-8163-b24b-e80029030a23/e1b82ac7-e477-4ba6-af8a-7b018bd27a2a?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=m2_06_villain.svg">
Structural Culprit: Cartesian Split + Padding, Tangent Projection, and Sync Risk
</image>

<image source="notion-file-block://44895647-fb2a-819a-a9e7-f916759c0074/84f17a4b-6ff2-4acc-a2b5-672ccb1b6be8?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=m2_07_dark_dilemma.svg">
Design Dilemma: Materialize Full W vs. Distort Sphere Geometry
</image>

<image source="notion-file-block://44895647-fb2a-8161-9251-c383b299f6a9/0cfb2cd6-2e58-4729-bc7d-201afdd236e7?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=m2_08_obs_verify.svg">
Observed Properties: Disjoint Shard Inner-Product Additivity & Self-Encoded Radius
</image>

<image source="notion-file-block://44895647-fb2a-81b4-8855-fb1b5913f302/4b02d975-a6e2-4f7a-bcc8-291578d0910a?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=m2_09_insight.svg">
Insight: Shard-Exact FP32 Cartesian Scalar Reduce and Ephemeral Radius Cache
</image>

<image source="notion-file-block://44895647-fb2a-8117-b3b0-ddd39df071ab/05ceefb8-6a2f-4b10-a24c-796143da30cb?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=m2_10_overview.svg">
MCore TensorParallelMuonH & TensorParallelMuonHT Architecture Overview
</image>

<image source="notion-file-block://44895647-fb2a-8192-a77c-f09389be00d3/8b74fe9f-010e-4d19-9dae-1bc2d20015eb?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=m2_11_q1_mech.svg">
Quest 1 Mechanism: Shard-Exact FP32 Logical Inner Product
</image>

<image source="notion-file-block://44895647-fb2a-8100-a818-eb9187b3b536/901670c6-77f2-4a51-afd5-8f5ac535b03c?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=m2_12_q2_mech.svg">
Quest 2 Mechanism: Zero-Sync MuonH & MuonHT Update Pipeline
</image>

<image source="notion-file-block://44895647-fb2a-8155-89db-fbf382983155/ea51c7ae-fa26-4365-a8bf-51716524dee2?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=m2_13_q3_mech.svg">
Quest 3 Mechanism: Stateless Radius Lifecycle and Explicit Process Groups
</image>

<image source="notion-file-block://44895647-fb2a-8143-8082-f0c730837e33/9788b67b-c18f-465e-81e3-021c86a9f1dd?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=m2_14_together.svg">
End-to-End MuonHT Step Across 4 Shards: (g0,t0)..(g1,t1)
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
