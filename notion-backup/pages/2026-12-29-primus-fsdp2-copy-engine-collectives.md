# Copy-engine (SDMA) FSDP2 all-gather & reduce-scatter via symmetric memory (Primus)

URL: https://app.notion.com/p/44595647fb2a819dbd28c2a5766e6d0e?pvs=204

Here is the result of "fetch" for the Page with URL https://app.notion.com/p/44595647fb2a819dbd28c2a5766e6d0e as of 2026-12-29T18:24:46.015Z:
<page url="https://app.notion.com/p/44595647fb2a819dbd28c2a5766e6d0e">
<ancestor-path>
<parent-data-source url="collection://ca8e198a-c473-4a1e-9548-62b56f47ff92" name="🏗️ Industrial Pretraining Architecture & Infra Tech Landscape (2026)"/>
<ancestor-2-database url="https://app.notion.com/p/76eec04f21284f68b8fa4d54ff512573" title=""/>
</ancestor-path>
<properties>
{"Category":"Comm/Compute Overlap","Core Mechanism":"Replaces CU-contending RCCL kernels in Primus AutoModel FSDP2 with AMD SDMA copy-engine collectives across three modules: (1) ce\\_[common.py](http://common.py) validates Linux >= 6.8, non-pre-release torch >= 2.15, NCCL\\_CTA\\_POLICY=2, and NCCL\\_CUMEM\\_ENABLE=1, rejects DDP/Megatron-FSDP and fsdp.pp\\_size > 1, warns when GPU\\_MAX\\_HW\\_QUEUES \\< 4, and patches FSDPState.\\_lazy\\_init so all ranks join two dist.all\\_reduce(MIN) votes before communicator creation and after probing symm\\_mem.rendezvous (checking TORCH\\_DIST\\_USE\\_NCCL2=1), plus an atexit Py\\_IncRef on \\_symm\\_mem\\_pools; (2) ce\\_all\\_[gather.py](http://gather.py) (primus\\_perf.fsdp\\_ce\\_all\\_gather) attaches SymmMemAllGather(group, 'NCCL') via set\\_custom\\_all\\_gather on non-root units (1 comm/group) for zero-CTA SDMA hipMemcpyBatchAsync + hipStreamBatchMemOp; (3) ce\\_reduce\\_[scatter.py](http://scatter.py) (primus\\_perf.fsdp\\_ce\\_reduce\\_scatter) keeps FSDP2 .grad outputs in ordinary HBM, uses one lazily-grown uint8 symm\\_mem \\_staging buffer per PG guarded by a \\_staging\\_free cuda.Event (wait\\_event + record\\_stream), runs dist.all\\_to\\_all\\_single(staging, input\\_tensor), and reduces locally in FP32 (AVG/SUM/PREMUL\\_SUM) rounding once to fsdp.reduce\\_dtype (falling back to RCCL for async calls or other ops).","Granularity":"Technique","Impact / Measured Results":"On 1 node x 8x MI355X (rocm/primus:v26.11, torch 2.15.0, RCCL 2.32.7, Linux 6.8, flux\\_1\\_schnell\\_sq256-BF16-pretrain, 100 steps, avg of per-run median step times over steps 4-98 excluding epoch boundary step 59): main (2baf36e66) runs at 1280.6 ms (235.3 GB peak); branch collectives off at 1276.8 ms (235.3 GB peak); collectives off + launch env (TORCH\\_DIST\\_USE\\_NCCL2=1, FSDP\\_ALL\\_GATHER\\_BACKEND=rccl\\_sdma, GPU\\_MAX\\_HW\\_QUEUES=\"4\") at 1250.2 ms (-26.5 ms / -2.1%); both collectives on + same launch env at 1200.8 ms (-49.4 ms / -4.0% SE 0.7 ms vs off+env; -79.8 ms / -6.2% vs main; 236.1 GB peak, +0.8 GB). 82 CPU unit tests pass (test\\_fsdp\\_copy\\_[engine.py](http://engine.py)); 4-GPU 1-D & 2x2 checks show 2x2 exact, 1-D BF16 max diff 9.5e-3, PREMUL\\_SUM max diff 7.6e-3; 100-step FLUX.1 loss matches within 0.000023 (vs 0.000013 noise on main), grad norm within 0.001. NOT disclosed: isolated ce\\_all\\_gather-only vs ce\\_reduce\\_scatter-only ablation on FLUX.1-schnell, multi-node SDMA+RMA-proxy scaling (NCCL\\_CROSS\\_NIC), or LLM/MoE FSDP2 benchmarks.","Layer":"Training Infra","Maturity":"Open-source available","Reference":"https://github.com/AMD-AGI/Primus/pull/1753","Source":["Primus"],"Technique":"Copy-engine (SDMA) FSDP2 all-gather & reduce-scatter via symmetric memory (Primus)","url":"https://app.notion.com/p/44595647fb2a819dbd28c2a5766e6d0e"}
</properties>
<iconMetadata>null</iconMetadata>
<content>
## Core idea

On AMD Instinct MI355X clusters running FSDP2, standard RCCL ring all-gather and reduce-scatter collectives launch compute shader CTAs that contend with overlapped forward/backward GEMMs on the same Compute Units (<code>CUs</code>), leaving hardware SDMA copy engines idle. At the same time, FSDP2 keeps reduce-scatter outputs as persistent <code>param.grad</code> tensors until <code>optimizer.step()</code>, so allocating reduce-scatter outputs in <code>symm_mem</code> leaks per-unit <code>cuMem</code> file descriptors until pool limits fail, and uncoordinated <code>symm_mem</code> initialization across ranks hangs when any rank lacks <code>TORCH_DIST_USE_NCCL2=1</code> or uses an older PyTorch build.

Primus PR #1753 adds FSDP2 copy-engine collectives in <code>primus/backends/automodel/distributed/</code> across three coordinated components:

1. <b>Two-vote gated lazy attach (</b><b><code>ce_common.py</code></b><b>)</b>: <code>install</code>, <code>attach</code>, <code>all_ranks</code>, <code>rendezvous_error</code>, <code>legacy_engine_hint</code>, and <code>pin_symm_mem_pools</code> validate Linux <code>>= 6.8</code>, non-pre-release <code>torch >= 2.15</code>, <code>NCCL_CTA_POLICY=2</code>, and <code>NCCL_CUMEM_ENABLE=1</code>; reject DDP, Megatron-FSDP, and <code>fsdp.pp_size > 1</code>; and warn if <code>GPU_MAX_HW_QUEUES < 4</code> (launcher defaults to <code>2</code>). Crucially, <code>FSDPState._lazy_init</code> is patched on every rank even when local checks fail so all ranks join two <code>dist.all_reduce(MIN)</code> votes (<code>all_ranks</code>): before communicator setup and after probing <code>symm_mem.rendezvous</code> (<code>TORCH_DIST_USE_NCCL2=1</code>). An <code>atexit</code> <code>Py_IncRef</code> pins <code>_symm_mem_pools</code> so exit cleanup never aborts communicators.
2. <b>Zero-CTA SDMA all-gather (</b><b><code>ce_all_gather.py</code></b><b>)</b>: Enabled via <code>primus_perf.fsdp_ce_all_gather</code> (with optional <code>fsdp_ce_all_gather_modules</code>), it attaches <code>SymmMemAllGather(group, "NCCL")</code> through <code>set_custom_all_gather</code> on non-root FSDP2 units (one communicator per unique process group). Outputs live in <code>symm_mem</code> and execute via RCCL zero-CTA SDMA <code>hipMemcpyBatchAsync</code> + <code>hipStreamBatchMemOp</code>, producing bit-identical results to RCCL.
3. <b>Single-staging-buffer reduce-scatter (</b><b><code>ce_reduce_scatter.py</code></b><b>)</b>: Enabled via <code>primus_perf.fsdp_ce_reduce_scatter</code> (plus <code>fsdp_ce_reduce_scatter_modules</code> and <code>fsdp_ce_reduce_scatter_debug_check_calls</code>), <code>CopyEngineReduceScatter</code> hooks <code>set_custom_reduce_scatter</code> while keeping FSDP2 <code>.grad</code> outputs in ordinary HBM. A single lazily-grown <code>uint8</code> <code>symm_mem</code> <code>_staging</code> buffer per process group—guarded by a <code>_staging_free</code> <code>cuda.Event</code> (<code>wait_event</code> + <code>record_stream</code>)—receives peer chunks via SDMA <code>dist.all_to_all_single(staging, input_tensor)</code>, then reduces locally in <b>FP32</b> (<code>AVG</code> -> <code>torch.mean</code>, <code>SUM</code> -> <code>torch.sum</code>, <code>PREMUL_SUM</code> -> <code>sum(dtype=float32).mul_(op.factor)</code>) before rounding once to <code>fsdp.reduce_dtype</code>. Async calls and unsupported reduce ops fall back cleanly to RCCL with a one-time warning.

## Impact & evaluation boundaries

- <b>1-node x 8x MI355X </b><b><code>flux_1_schnell_sq256-BF16-pretrain</code></b><b> (</b><b><code>rocm/primus:v26.11</code></b><b>, </b><b><code>torch 2.15.0</code></b><b>, </b><b><code>RCCL 2.32.7</code></b><b>, Linux </b><b><code>6.8</code></b><b>, 100 steps, mean of per-run median step times over steps 4–98 excluding epoch boundary step 59)</b>:
  - <code>main (2baf36e66)</code>: <code>1280.6 ms</code> (<code>1280.7, 1280.5</code>), <code>235.3 GB</code> peak memory.
  - <code>branch, collectives off</code>: <code>1276.8 ms</code> (<code>1281.0, 1272.5</code>, <code>-3.9 ms</code>, SE <code>4.3 ms</code>), <code>235.3 GB</code> peak.
  - <code>branch, collectives off + launch env</code> (<code>TORCH_DIST_USE_NCCL2=1</code>, <code>FSDP_ALL_GATHER_BACKEND=rccl_sdma</code>, <code>GPU_MAX_HW_QUEUES="4"</code>): <code>1250.2 ms</code> (<code>1250.0, 1250.0, 1248.5, 1251.5, 1251.3</code>; <code>-26.5 ms</code> / <code>-2.1%</code>), <code>235.3 GB</code> peak.
  - <code>branch, both collectives on + same launch env</code>: <code>1200.8 ms</code> (<code>1202.0, 1199.5, 1201.0, 1200.5, 1201.0</code>) — <b><code>-49.4 ms</code></b><b> (</b><b><code>-4.0%</code></b><b>, SE </b><b><code>0.7 ms</code></b><b>)</b> vs off+env and <b><code>-79.8 ms</code></b><b> (</b><b><code>-6.2%</code></b><b>)</b> vs <code>main</code>, at <code>236.1 GB</code> peak (<code>+0.8 GB</code>).
- <b>Verification & numerical parity</b>:
  - 82 CPU unit tests pass (<code>tests/unit_tests/backends/automodel/test_fsdp_copy_engine.py</code>).
  - 4-GPU 1-D & 2x2 mesh validation: <code>2x2</code> exact match, <code>1-D</code> BF16 max diff <code>9.5e-3</code>, <code>PREMUL_SUM</code> max diff <code>7.6e-3</code>.
  - 100-step FLUX.1-schnell training loss agrees within <code>0.000023</code> (vs <code>0.000013</code> run-to-run noise on <code>main</code>), and grad norm agrees within <code>0.001</code>.
- <b>Evaluation boundaries (NOT disclosed)</b>: isolated <code>ce_all_gather</code>-only vs <code>ce_reduce_scatter</code>-only ablation on FLUX.1-schnell, multi-node SDMA + RMA-proxy scaling (<code>NCCL_CROSS_NIC</code>), and LLM/MoE FSDP2 training benchmarks.

## Public resources

- Primary PR: [AMD-AGI/Primus#1753 — Copy-engine (SDMA) FSDP2 all-gather & reduce-scatter via symmetric memory](https://github.com/AMD-AGI/Primus/pull/1753) (commit <code>023209d</code>, merged 2026-12-29)
- Implementation: <code>primus/backends/automodel/distributed/{ce_common.py,ce_all_gather.py,ce_reduce_scatter.py}</code>, <code>primus/backends/automodel/patches/{_conditions.py,fsdp_ce_all_gather_patches.py,fsdp_ce_reduce_scatter_patches.py}</code>
- Docs & tests: <code>docs/04-technical-guides/rccl-sdma-torchtitan.md</code>, <code>examples/automodel/README.md</code>, <code>tests/unit_tests/backends/automodel/test_fsdp_copy_engine.py</code>

## Relationship to existing entries

- Extends Primus communication optimizations alongside <mention url="https://app.notion.com/p/44095647fb2a81f9a60aec644b2d8d80">Token-dedup MoE All-to-All & co-activation KL expert placement (Primus)</mention>, targeting dense/diffusion FSDP2 parameter & gradient collectives on AMD MI355X SDMA engines.
- Shares the symmetric-memory transport foundation explored on NVIDIA/Megatron-LM in <mention url="https://app.notion.com/p/41d95647fb2a8195a14bef1b2d8bfaa5">Symmetric-memory all-gather for GTP_remat (AG input shards and gather tickets born in the NCCL-window-registered GTP pool; --gtp-remat-nccl-ub [ag] [rs])</mention>, adapted here to ROCm/RCCL zero-CTA SDMA and single-staging-buffer reduce-scatter for FSDP2.
- Complements HSDP stream-level outer reduction overlap in <mention url="https://app.notion.com/p/40d95647fb2a81dc9c5bec3a8f7f129c">DP-outer gradient-reduction overlap in Megatron-FSDP v2 (separate outer_reduction_stream for HSDP / HFSDP)</mention> by freeing GPU CUs during inner-shard collectives.

## Research follow-ups

- [ ] Isolate <code>fsdp_ce_all_gather</code> alone vs <code>fsdp_ce_all_gather + fsdp_ce_reduce_scatter</code> on FLUX.1-schnell and multi-node MI355X LLM FSDP2 runs.
- [ ] Evaluate multi-node SDMA + RDMA proxy interaction (<code>NCCL_CROSS_NIC</code>) when crossing node boundaries beyond 8x MI355X.
- [ ] Explore relaxing the <code>fsdp.pp_size == 1</code> guard using explicit stage-local barrier ordering or pre-initialized <code>symm_mem</code> communicators.

## Papers & slides

- GitHub deck folder: [2026-12-29-primus-fsdp2-copy-engine-collectives](https://github.com/wang-zerui/pretraining-landscape-decks/tree/main/decks/infra/2026-12-29-primus-fsdp2-copy-engine-collectives)
- Companion deck (<code>.pptx</code> and <code>.pdf</code>):

<file source="notion-file-block://44595647-fb2a-8104-ba96-ff67a7ffa135/40573b4e-e7a8-49c4-8327-f563c2fbe680?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=2026-12-29-primus-fsdp2-copy-engine-collectives.pptx" />

<pdf source="notion-file-block://44595647-fb2a-81e8-be80-ed6c5e1b102f/b974d23a-8a6b-4096-aea0-b2dd6cbbc949?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=2026-12-29-primus-fsdp2-copy-engine-collectives.pdf" />

### Slide architecture & mechanism figures

<image source="notion-file-block://44595647-fb2a-81ea-9df4-c761090e6018/34c5d007-e8ce-44e6-94b2-e5592e521961?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d2_01_hook_fsdp2.svg">
FSDP2 Overlapped Execution on MI355X
</image>

<image source="notion-file-block://44595647-fb2a-813a-9b8f-e3dab70ce55f/f128ec42-a7a6-4f8d-a0a2-34d9f82e313b?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d2_02_bg_toy.svg">
FSDP2 Model Hierarchy (58 Units) and Per-GPU Engines
</image>

<image source="notion-file-block://44595647-fb2a-8154-8e21-c303606b8534/07e355de-58e7-4a1c-b734-485a13149c24?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d2_03_bg_rccl_cta.svg">
Default RCCL Ring Kernels Contend on GPU CUs
</image>

<image source="notion-file-block://44595647-fb2a-81d7-948e-eb287b50edff/1a233bbc-aa45-4821-b82d-5be0bb6ea3ef?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d2_04_suitor_ag_only.svg">
Suitor 1: SDMA All-Gather Only Leaves RS on CUs
</image>

<image source="notion-file-block://44595647-fb2a-8170-82f8-d6840ce9c278/7301dc6f-876d-4f4c-a6a8-ce6b90e33788?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d2_05_suitor_per_unit_symm.svg">
Suitor 2: Symm-Mem Output Grads Exhaust cuMem FDs
</image>

<image source="notion-file-block://44595647-fb2a-8138-aeaa-cc9b0a18a760/290584e2-e1eb-430b-83b6-c1d8e9946c20?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d2_06_villain.svg">
Structural Culprits: CU-Contending Kernels & Fragile Symm-Mem Setup
</image>

<image source="notion-file-block://44595647-fb2a-8191-b14e-f4414cbab848/ba626564-67c9-4638-bc84-e1099386bedd?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d2_07_dark_dilemma.svg">
Design Dilemma: Keep RCCL Compute Kernels vs Naive Symm-Mem Attach
</image>

<image source="notion-file-block://44595647-fb2a-81cd-8de3-e5780939c8e7/d0763acf-f86c-46d2-96d4-dba14a1e8ca7?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d2_08_insight.svg">
Core Insight: Full SDMA FSDP2 Collectives
</image>

<image source="notion-file-block://44595647-fb2a-81d8-aeb7-ffd7b9c91fff/7e67002f-4703-4696-b2f6-9dbaca3bfe19?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d2_09_overview.svg">
Primus AutoModel Copy-Engine Collectives Architecture
</image>

<image source="notion-file-block://44595647-fb2a-81ee-9c13-fbb97e340491/fd41b84a-4769-4c7e-8f6e-81c32e9447a1?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d2_10_q1_problem.svg">
Problem 1: Uncoordinated Symm-Mem Attach Hangs Clusters
</image>

<image source="notion-file-block://44595647-fb2a-8148-85aa-c4833b0b456f/739448c2-f9ca-45dd-9557-2103e7a8c11f?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d2_11_q1_straw.svg">
Q1 Strawmen: Skip Patch Locally vs Default 2 HW Queues
</image>

<image source="notion-file-block://44595647-fb2a-81ad-9f4b-e042b7c57cb3/afc4a8f2-3a9d-464a-a84b-973601c0a63d?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d2_12_q1_mech_s3.svg">
Q1 Mechanism: Two-Vote Gated Lazy Attach (ce\_[common.py](http://common.py))
</image>

<image source="notion-file-block://44595647-fb2a-815a-bf07-fad3a37faa09/cb9f07c8-7bb4-496e-b9d6-361a84c30a68?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d2_13_q2_problem.svg">
Problem 2: Standard FSDP2 All-Gather Contends on GPU CUs
</image>

<image source="notion-file-block://44595647-fb2a-8124-8710-e8f3d6b08959/792f47ba-398b-4e34-bfe6-145ea2c01fe1?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d2_14_q2_mech_s2.svg">
Q2 Mechanism: Zero-CTA SymmMemAllGather (ce\_all\_[gather.py](http://gather.py))
</image>

<image source="notion-file-block://44595647-fb2a-817b-a9bf-f12827e9b389/c6e2fd36-bf7a-4f38-8e17-36a62e3be440?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d2_15_q3_problem.svg">
Problem 3: Reduce-Scatter Output Becomes Persistent .grad
</image>

<image source="notion-file-block://44595647-fb2a-817b-b156-ea6ceb8556f5/30b10efb-a479-4936-a1d2-0b02cf850648?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d2_16_q3_straw.svg">
Q3 Strawmen: Unsynced Staging vs Blind Async / Ops
</image>

<image source="notion-file-block://44595647-fb2a-8195-92f2-cd53b3809b23/e79ccccb-4040-4f26-bb18-9dbf39c16960?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d2_17_q3_mech_s3.svg">
Q3 Mechanism: Single-Staging-Buffer Reduce-Scatter (ce\_reduce\_[scatter.py](http://scatter.py))
</image>

<image source="notion-file-block://44595647-fb2a-8138-b1e1-f5cfc01286e8/bb4c0f3a-f1bd-49a3-a8b8-12d6f5aa1ed6?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d2_18_together.svg">
End-to-End Execution: Dedicated CUs + 4+ HW Queues + SDMA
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
