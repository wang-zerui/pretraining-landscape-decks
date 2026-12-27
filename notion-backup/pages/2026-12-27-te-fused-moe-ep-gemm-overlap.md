# FusedMoE: disjoint-SM EP dispatch/combine and grouped-GEMM overlap (TE CuTeDSL + NCCL EP)

URL: https://app.notion.com/p/44395647fb2a81929f9ee5253b4db519?pvs=204

Here is the result of "fetch" for the Page with URL https://app.notion.com/p/44395647fb2a81929f9ee5253b4db519 as of 2026-12-27T18:31:28.972Z:
<page url="https://app.notion.com/p/44395647fb2a81929f9ee5253b4db519">
<ancestor-path>
<parent-data-source url="collection://ca8e198a-c473-4a1e-9548-62b56f47ff92" name="🏗️ Industrial Pretraining Architecture & Infra Tech Landscape (2026)"/>
<ancestor-2-database url="https://app.notion.com/p/76eec04f21284f68b8fa4d54ff512573" title=""/>
</ancestor-path>
<properties>
{"Category":"Comm/Compute Overlap","Core Mechanism":"FusedMoE (TE PR #3906, commit b9a8df3 across ep\\_gemm.h, moe\\_[overlap.py](http://overlap.py), and CuTeDSL/ep\\_gemm) collapses MoeDispatch -> GroupedLinear -> ScaledSwiGLU -> GroupedLinear -> MoeCombine across forward and backward on SM 10.0/10.3/10.7 within one NVLink domain (NCCL EP >= 0.3.1, zero\\_copy=False, alignment=256). Disjoint SM partitioning overlaps per-256-row dispatch slabs with head/tail FC1+SwiGLU (nvte\\_ep\\_dispatch\\_gemm\\_fwd), all-SM FC2 chunk 0 followed by \\<=1024-col combine slices (nvte\\_ep\\_combine\\_gemm\\_fwd), and symmetric backward stages (nvte\\_ep\\_combine\\_gemm\\_bwd, nvte\\_ep\\_dispatch\\_gemm\\_bwd), sharing one 128-byte aligned workspace.","Granularity":"Technique","Impact / Measured Results":"Not measured yet (PR #3906 publishes no forward/backward latency, throughput, or speedup numbers). Ships bench\\_moe\\_[overlap.py](http://overlap.py) benchmark harness (defaults: tokens\\_per\\_rank=4096, hidden\\_dim=7168, ffn=2048, top\\_k=8, num\\_local\\_experts=64, alignment=256, recv\\_capacity\\_per\\_rank=131072, comm\\_sms=32,32,32,32), requires NVTE\\_ENABLE\\_CUTEDSL\\_BACKEND=1, NVTE\\_WITH\\_CUTEDSL=1, external NVTE\\_MOE\\_OVERLAP kernels, NCCL EP >= 0.3.1, SM 10.0/10.3/10.7, single NVLink domain; delay\\_wgrad\\_compute is unsupported. Not disclosed: benchmark latencies/speedups, comm\\_sms sweep sensitivity, or multi-rank scaling numbers.","Layer":"Training Infra","Maturity":"Open-source available","Reference":"https://github.com/NVIDIA/TransformerEngine/pull/3906","Source":["TransformerEngine"],"Technique":"FusedMoE: disjoint-SM EP dispatch/combine and grouped-GEMM overlap (TE CuTeDSL + NCCL EP)","url":"https://app.notion.com/p/44395647fb2a81929f9ee5253b4db519"}
</properties>
<iconMetadata>null</iconMetadata>
<content>
## Core idea

NVIDIA TransformerEngine PR #3906 (merged 2026-12-14, commit <code>b9a8df3</code> across <code>ep_gemm.h</code>, <code>moe_overlap.py</code>, <code>common/CuTeDSL/ep_gemm</code>, and <code>examples/pytorch/ep/bench/bench_moe_overlap.py</code>) introduces <code>FusedMoE</code>, a single fused operator that collapses <code>MoeDispatch -&gt; GroupedLinear -&gt; ScaledSwiGLU -&gt; GroupedLinear -&gt; MoeCombine</code> across forward and backward on Blackwell (<code>SM 10.0</code>, <code>10.3</code>) and Rubin (<code>SM 10.7</code>) within a single NVLink domain. Instead of running full-GPU barriered EP collectives sequentially around MoE GEMMs, <code>FusedMoE</code> partitions Streaming Multiprocessors (SMs) disjointly between CuTeDSL grouped-GEMM kernels and NCCL EP kernels (<code>NCCL EP &gt;= 0.3.1</code>, <code>zero_copy=False</code>, <code>alignment=256</code>) and coordinates slab/chunk readiness in device memory so dispatch, expert compute, and combine overlap inside one CUDA-graph-capturable pass.

Three mechanisms orchestrate disjoint-SM communication/compute overlap across forward and backward:

1. <b>Per-slab dispatch & head/tail FC1 scheduling (</b><b><code>nvte_ep_dispatch_gemm_fwd</code></b><b>)</b>: Forward dispatch runs on <code>dispatch_fwd_num_sms</code> SMs and signals readiness per <code>256</code>-row token slab while FC1 + ScaledSwiGLU executes its head wave on the remaining SMs, then expands its tail wave onto freed dispatch SMs (unless <code>reserved_sms &gt; 0</code>). In eager mode, <code>ep_prepare</code> overlaps with input quantization via a <code>counts_ready</code> CUDA event; fixed <code>recv_capacity_per_rank</code> (divisible by <code>256</code>) supports CUDA graph capture after warmup.
2. <b>All-SM initial FC2 + hidden-chunked combine (</b><b><code>nvte_ep_combine_gemm_fwd</code></b><b>)</b>: FC2 chunk 0 runs across all SMs to saturate early math, after which combine runs on <code>combine_fwd_num_sms</code> SMs and streams <code>&lt;= 1024</code>-column (<code>combine_chunk_hidden</code>) output slices concurrently alongside remaining FC2 chunks. <code>_Bf16Operands</code> multiplies <code>recv_topk_weights</code> inside SwiGLU, whereas <code>_MXFP8Operands</code> multiplies inside FC2 combine (<code>hidden_dim % 512</code>, <code>ffn_dim % 256</code>, optional <code>glu_interleave_size=32</code> or gate-then-up with <code>ffn % 128</code>).
3. <b>Symmetric backward overlap & shared workspace (</b><b><code>nvte_ep_combine_gemm_bwd</code></b><b>, </b><b><code>nvte_ep_dispatch_gemm_bwd</code></b><b>, </b><b><code>nvte_ep_overlap_workspace_size</code></b><b>)</b>: <code>nvte_ep_combine_gemm_bwd</code> overlaps backward dispatch with dGLU head/tail before an all-SM MXFP8 requant + FC2 wgrad; <code>nvte_ep_dispatch_gemm_bwd</code> runs FC1 dgrad on all SMs then overlaps backward combine with FC1 wgrad (or falls back to chunked dgrad when <code>weight_grad</code> is null). All four entry points reuse one <code>128</code>-byte aligned workspace; frozen FC1/FC2 skips saving wgrad inputs, and <code>delay_wgrad_compute</code> is unsupported.

## Impact & evaluation boundaries

<b>Current status: NOT measured yet (no forward/backward latency, throughput, or speedup numbers are published in PR #3906)</b>.

- <b>Shipped benchmark harness (</b><b><code>examples/pytorch/ep/bench/bench_moe_overlap.py</code></b><b>)</b>: Provides reproducible benchmarking for fused vs unfused dispatch/GEMM/combine with default MoE shape <code>tokens_per_rank=4096</code>, <code>hidden_dim=7168</code>, <code>ffn=2048</code>, <code>top_k=8</code>, <code>num_local_experts=64</code>, <code>alignment=256</code>, <code>recv_capacity_per_rank=131072</code>, and <code>comm_sms=32,32,32,32</code>, gated by <code>NVTE_ENABLE_CUTEDSL_BACKEND=1</code>, <code>NVTE_WITH_CUTEDSL=1</code>, external <code>NVTE_MOE_OVERLAP</code> kernel tree, and <code>NCCL EP &gt;= 0.3.1</code>.
- <b>Hardware & scope constraints</b>: Requires Blackwell (<code>SM 10.0</code>, <code>10.3</code>) or Rubin (<code>SM 10.7</code>), single NVLink domain, <code>zero_copy=False</code>, and padded <code>alignment=256</code>; <code>delay_wgrad_compute</code> is unsupported.

<b>Not disclosed / evaluation boundaries</b>:

- Absolute forward/backward microsecond latencies or speedup vs unfused TE + NCCL EP baselines on B200/GB200/GB300/Rubin.
- Scaling sensitivity across SM split ratios (<code>comm_sms</code>) and NVLink-domain EP sizes (e.g., EP8 / EP16 / EP64 / EP72).
- End-to-end training MFU impact or numerical convergence parity comparisons.

## Public resources

- Primary PR: [NVIDIA/TransformerEngine#3906](https://github.com/NVIDIA/TransformerEngine/pull/3906) (merged 2026-12-14, commit <code>b9a8df3</code>)
- Key files: <code>transformer_engine/common/include/transformer_engine/ep_gemm.h</code>, <code>transformer_engine/pytorch/ops/fused/moe_overlap.py</code>, <code>common/CuTeDSL/ep_gemm</code>, <code>docs/envvars.rst</code>, <code>examples/pytorch/ep/bench/bench_moe_overlap.py</code>

## Relationship to existing entries

- Extends EP communication/overlap backends including <mention url="https://app.notion.com/p/3e7e3ebd211b43769e3a8acb1883c7f6">HybridEP + FlexDispatcher</mention>, <mention url="https://app.notion.com/p/d471baa2bcdf452592855568ee99f726">DeepEP v2 (EP communication library)</mention>, and <mention url="https://app.notion.com/p/0e6015aa2a8449ff917574f6139df4c2">1F1B / batch-level EP all-to-all overlap</mention> by overlapping inside a single microbatch via disjoint SM partitioning and 256-row slab / 1024-col hidden chunking rather than dual-microbatch 1F1B scheduling.
- Parallels <mention url="https://app.notion.com/p/40795647fb2a810585eaf1befeb62e3e">MoK MoE megakernel backend in MCore (SM-partitioned fused dispatch + expert FFN + combine)</mention> and <mention url="https://app.notion.com/p/40595647fb2a81ee812ee68ee7b45089">MoE paged stash on device-initiated GroupedLinear (sync-free paged packing of capacity-padded expert activations)</mention> inside TransformerEngine's native CuTeDSL + NCCL EP stack.
- Builds on TE CuTeDSL / Blackwell MXFP8 infrastructure including <mention url="https://app.notion.com/p/44195647fb2a81e3987dfea52e4ec866">Register-resident CuTeDSL kernel for gated MXFP8 activations (MXFP8GatedQuantizeG2RKernel)</mention> and <mention url="https://app.notion.com/p/44295647fb2a818cac81ef52351c1028">Cached GEMM-swizzled scales for primary MXFP8/NVFP4 weights (TE weight workspaces + noop refresh)</mention>.

## Research follow-ups

- [ ] Run <code>examples/pytorch/ep/bench/bench_moe_overlap.py</code> on Blackwell (B200/GB200/GB300) across EP8–EP64 and sweep <code>comm_sms</code> to characterize latency vs SM-starvation tradeoffs against unfused NCCL EP + TE GroupedLinear.
- [ ] Evaluate CUDA-graph replay stability with fixed <code>recv_capacity_per_rank</code> vs dynamic token counts under imbalanced routing.
- [ ] Compare SM-partitioned intra-microbatch overlap (<code>FusedMoE</code>) against dual-microbatch 1F1B overlap and MCore <code>MoK</code> megakernel at full model layer scale.

## Papers & slides

Companion USENIX-style talk deck (20 logical slides / 25 PDF pages, 16 custom SVG architecture/workflow diagrams, explicitly stating <i>not measured yet</i>, with Chinese speaker notes):

- <b>Story arc (Plot P1+P3)</b>: Challenges running full-GPU barriered EP dispatch/combine sequentially around MoE FC1/FC2 or relying solely on two-microbatch 1F1B splitting. <code>FusedMoE</code> reserves disjoint SM subsets for NCCL EP (>= 0.3.1) and TE CuTeDSL grouped GEMMs, synchronizing via <code>256</code>-row dispatch slabs (with head/tail FC1 expansion) and <code>&lt;= 1024</code>-col hidden combine chunks over one shared <code>128</code>-byte aligned workspace across all four fwd/bwd entry points.
- <b>GitHub Deck Folder</b>: [2026-12-27-te-fused-moe-ep-gemm-overlap (branch survey/2026-12-27)](https://github.com/wang-zerui/pretraining-landscape-decks/tree/survey/2026-12-27/decks/infra/2026-12-27-te-fused-moe-ep-gemm-overlap)

<file source="notion-file-block://44395647-fb2a-8113-9fae-c5cc6d82ed67/2a64ea74-4c9c-42d3-9108-1d9b0c040330?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=2026-12-27-te-fused-moe-ep-gemm-overlap.pptx" />

<pdf source="notion-file-block://44395647-fb2a-81d0-862c-c07d5c71a2c4/b8c69687-00d7-40ef-9d22-2518bf390c26?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=2026-12-27-te-fused-moe-ep-gemm-overlap.pdf" />

<image source="notion-file-block://44395647-fb2a-8102-ada1-c41481e9e60c/5d3910df-8d62-47ed-bff0-14e0c91b6b53?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d2_01_hook.svg">
FusedMoE: overlapping EP collectives and grouped GEMMs via disjoint SMs
</image>

<image source="notion-file-block://44395647-fb2a-81f4-92db-cbf05882a2ac/b9d9b3be-b604-44c2-8840-a2f68f4a6406?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d2_02_bg_toy.svg">
Running example MoE shape (4096 tok/rank, H=7168, FFN=2048, 64 local experts)
</image>

<image source="notion-file-block://44395647-fb2a-819b-a1c6-e1bbd19ddfa8/875ea5b0-5433-42c0-b666-4d4727b432bb?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d2_03_suitor_unfused.svg">
Suitor 1 rejected: full-GPU barriered dispatch/FC1/FC2/combine leaves SMs idle
</image>

<image source="notion-file-block://44395647-fb2a-818b-8019-e1be469ac568/e298f632-bcb6-4435-96d8-d9c819f276c9?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d2_04_suitor_1f1b.svg">
Suitor 2 rejected: 1F1B dual-microbatch overlap halves batch granularity & adds memory
</image>

<image source="notion-file-block://44395647-fb2a-81c2-814d-c8fd4c98771d/cfea7940-8bf0-4f08-bd19-dcf5192391a8?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d2_05_villain.svg">
Root cause: coarse tensor-wide barriers block pipelined token-slab execution
</image>

<image source="notion-file-block://44395647-fb2a-813c-931b-fd2c9cb7c722/a305dfa4-5a1e-4353-b1e0-5811ed0fb5ac?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d2_06_dark.svg">
Design tension between fine-grained overlap and CUDA-graph / SM saturation
</image>

<image source="notion-file-block://44395647-fb2a-8153-bc99-cf1cd1bc306b/970ffb89-80d7-4e07-b565-68da8fa1eb88?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d2_07_obs_signals.svg">
Key structural levers: 256-row slab signals, tail SM handoff, and 1024-col combine slices
</image>

<image source="notion-file-block://44395647-fb2a-8186-9cd7-fba0493029f9/63978c6a-8a66-4138-ac50-172a511ed78f?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d2_08_insight.svg">
Core insight: disjoint SM partitioning + device-level slab/chunk signaling in FusedMoE
</image>

<image source="notion-file-block://44395647-fb2a-814e-b769-ddd72d0d2cd2/1da3cd86-08bf-44bf-9f59-182ca3542eec?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d2_09_overview.svg">
FusedMoE architecture across PyTorch, ep\_gemm.h, CuTeDSL, and NCCL EP (>= 0.3.1)
</image>

<image source="notion-file-block://44395647-fb2a-81b3-869e-e8449f070f17/091a4641-36e7-4a9b-aec2-92d4b8e1bfac?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d2_10_q1_problem.svg">
Challenge 1: overlapping EP dispatch with FC1 + SwiGLU across dynamic token arrivals
</image>

<image source="notion-file-block://44395647-fb2a-811c-a8bc-e7e0f70aaaaf/eb218aeb-1fe5-4309-a816-fba86f48c6a2?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d2_11_q1_mech_s3.svg">
Mechanism 1: nvte\_ep\_dispatch\_gemm\_fwd with 256-row slabs and head/tail SM waves
</image>

<image source="notion-file-block://44395647-fb2a-813b-bb1d-c27c15e6d8fd/bffb42c2-4e01-4847-b24c-734afe14e3cd?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d2_12_q2_problem.svg">
Challenge 2: starting combine early while keeping FC2 compute and BF16/MXFP8 weights intact
</image>

<image source="notion-file-block://44395647-fb2a-817f-bb4c-ce72b8133857/a24f658c-a01e-4136-9dd5-f02d4cf38f9b?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d2_13_q2_mech_s3.svg">
Mechanism 2: nvte\_ep\_combine\_gemm\_fwd with all-SM chunk 0 and 1024-col combine slices
</image>

<image source="notion-file-block://44395647-fb2a-81df-a553-f9ebbc0262ee/0fa0e421-c22c-47f7-9760-4213c0fa48c5?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d2_14_q3_problem.svg">
Challenge 3: overlapping both backward stages, frozen weights, and workspace HBM
</image>

<image source="notion-file-block://44395647-fb2a-813d-b009-cf03c4f049c1/9b815bb3-7126-4538-9b23-b66b1c8a0948?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d2_15_q3_mech_s2.svg">
Mechanism 3: symmetric bwd kernels + single 128-byte aligned workspace reuse
</image>

<image source="notion-file-block://44395647-fb2a-8164-8e73-d14feeee3e8a/c4a98929-f0dd-4a4c-b0b4-859f49aff6fb?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d2_16_together.svg">
Putting it together: full 4-kernel forward/backward pipeline and readiness timeline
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
