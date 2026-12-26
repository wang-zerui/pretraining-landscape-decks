# Cached GEMM-swizzled scales for primary MXFP8/NVFP4 weights (TE weight workspaces + noop refresh)

URL: https://app.notion.com/p/44295647fb2a818cac81ef52351c1028?pvs=204

Here is the result of "fetch" for the Page with URL https://app.notion.com/p/44295647fb2a818cac81ef52351c1028 as of 2026-12-26T18:26:50.145Z:
<page url="https://app.notion.com/p/44295647fb2a818cac81ef52351c1028">
<ancestor-path>
<parent-data-source url="collection://ca8e198a-c473-4a1e-9548-62b56f47ff92" name="🏗️ Industrial Pretraining Architecture & Infra Tech Landscape (2026)"/>
<ancestor-2-database url="https://app.notion.com/p/76eec04f21284f68b8fa4d54ff512573" title=""/>
</ancestor-path>
<properties>
{"Category":"Low-Precision & Quantization","Core Mechanism":"Module-owned weight workspaces (get\\_quantized\\_weight\\_workspaces, get\\_group\\_quantized\\_weight\\_workspace across module/[base.py](http://base.py) quantize\\_weight(), Linear, LayerNormLinear, LayerNormMLP, and GroupedLinear) cache out-of-place GEMM-swizzled scale copies across gradient-accumulation microbatches while leaving primary MXFP8/NVFP4 weights and compact scales untouched (quantizer.optimize\\_for\\_gemm disabled). Out-of-place helpers (make\\_tensors\\_optimized\\_for\\_gemm, make\\_grouped\\_tensor\\_optimized\\_for\\_gemm) dispatch to tex.multi\\_tensor\\_swizzle\\_scales\\_for\\_gemm\\_ / tex.grouped\\_swizzle\\_for\\_gemm and CUDA kernels (nvte\\_multi\\_tensor\\_swizzle\\_scaling\\_factors\\_noop, nvte\\_swizzle\\_grouped\\_scaling\\_factors\\_noop in swizzle.h/.cu/.cpp) that mark destinations \\_with\\_gemm\\_swizzled\\_scales = True, invalidate stale caches on data-pointer changes (\\_rowwise\\_data/\\_columnwise\\_data or rowwise\\_data/columnwise\\_data), and short-circuit on-device via swizzle\\_is\\_noop(noop) when noop\\[0\\] == 1.0f under CUDA graphs (skip\\_fp8\\_weight\\_update\\_tensor). Caching explicitly skips FSDP parameters (is\\_fsdp2, fsdp\\_group, <b>fsdp\\_param</b>), is\\_distributed\\_weight, DebugQuantizer, use\\_compiled\\_op, and individual NVFP4 weights lacking columnwise data.","Granularity":"Technique","Impact / Measured Results":"Measured over 4-microbatch fwd/bwd intervals including first-microbatch refresh (19fc185ec5 vs 42e2b392c7, fuse\\_wgrad\\_accumulation=False): Linear MXFP8 (8192->8192) saves -1.79% eager 1024 tok (1.704->1.673 ms), -0.60% eager 8192 tok (8.193->8.144 ms), -0.92% graph 1024 tok (1.604->1.589 ms), -0.03% graph 8192 tok (8.177->8.174 ms). GroupedLinear MXFP8 (8 experts, 7168->4096) saves -1.23%/-0.56% eager (4.160->4.109 ms / 6.331->6.296 ms) and -1.05%/-0.66% graph for split-quantize, -1.11%/-0.80% eager and -1.12%/-0.91% graph for GroupedTensor per-expert, and -2.19% eager 1024 tok (3.583->3.504 ms), -1.90% eager 8192 tok (6.181->6.063 ms), -1.69%/-1.21% graph for single GroupedTensor. NVFP4 CUDA graph (7168->4096) saves -3.34% on Linear 2D (256 tok, 537.01->519.09 us) and -2.15% to -2.33% across 2-expert GroupedTensor 1D/2D (512 tok). Not disclosed: isolated swizzle-kernel timing, exact HBM byte overhead of cached scale\\_inv buffers, end-to-end multi-node LLM step-time impact, or FSDP/use\\_compiled\\_op alternatives.","Layer":"Training Infra","Maturity":"Open-source available","Reference":"https://github.com/NVIDIA/TransformerEngine/pull/3831","Source":["TransformerEngine"],"Technique":"Cached GEMM-swizzled scales for primary MXFP8/NVFP4 weights (TE weight workspaces + noop refresh)","url":"https://app.notion.com/p/44295647fb2a818cac81ef52351c1028"}
</properties>
<iconMetadata>null</iconMetadata>
<content>
## Core idea

NVIDIA TransformerEngine PR #3831 eliminates redundant per-microbatch and per-GEMM swizzle work when quantizing primary MXFP8 and NVFP4 weights across gradient-accumulation windows. Previously, weight quantizers were left in compact (<code>_with_gemm_swizzled_scales = False</code>) layout because primary tensors exposed to optimizers cannot be mutated in place, forcing <code>tex.gemm</code> to re-swizzle weight <code>scale_inv</code> buffers on every microbatch. PR #3831 keeps primary weights and compact scales untouched (with <code>quantizer.optimize_for_gemm</code> disabled during weight quantization) and maintains module-owned cached quantized weight workspaces (<code>_quantized_weight_workspaces</code> / <code>_grouped_weight_workspace</code>) carrying GEMM-swizzled scale layouts across forward and backward passes.

Three mechanisms make cached weight workspaces safe across eager execution, CUDA graphs, and MoE grouped weights:

1. <b>Module-owned workspaces & pointer invalidation (</b><b><code>get_quantized_weight_workspaces</code></b><b> / </b><b><code>get_group_quantized_weight_workspace</code></b><b>)</b>: Across <code>module/base.py</code> (<code>quantize_weight()</code>), <code>Linear</code>, <code>LayerNormLinear</code>, <code>LayerNormMLP</code>, and <code>GroupedLinear</code> (both split-quantize and single/per-expert <code>GroupedTensor</code> paths), modules reuse cached workspaces when <code>is_first_microbatch=False</code> (or when the CUDA-graph flag indicates no weight update) and automatically invalidate the cache if underlying <code>_rowwise_data</code> / <code>_columnwise_data</code> (or <code>rowwise_data</code> / <code>columnwise_data</code>) data pointers change.
2. <b>Out-of-place scale swizzling with device-side noop gating (</b><b><code>swizzle_is_noop</code></b><b>)</b>: <code>make_tensors_optimized_for_gemm</code> and <code>make_grouped_tensor_optimized_for_gemm</code> extend <code>tex.multi_tensor_swizzle_scales_for_gemm_</code> / <code>tex.grouped_swizzle_for_gemm</code> and C++/CUDA kernels (<code>nvte_multi_tensor_swizzle_scaling_factors_noop</code>, <code>nvte_swizzle_grouped_scaling_factors_noop</code> in <code>swizzle.h</code> / <code>swizzle.cu</code> / <code>swizzle.cpp</code>) with optional <code>out</code> and <code>noop</code> tensor arguments. Under CUDA graphs, <code>skip_fp8_weight_update_tensor</code> drives <code>noop[0] == 1.0f</code> so the kernel returns on-device without CPU branching or scale writes, while the binding marks destination tensors <code>_with_gemm_swizzled_scales = True</code>.
3. <b>Explicit safety exclusions</b>: Caching skips FSDP-managed weights (<code>self.is_fsdp2</code>, <code>self.fsdp_group is not None</code>, or <code>__fsdp_param__</code>), <code>is_distributed_weight</code>, <code>DebugQuantizer</code>, <code>use_compiled_op</code> (custom-op aliasing restrictions), and individual NVFP4 weights missing columnwise data.

## Impact & evaluation boundaries

<b>4-microbatch fwd/bwd interval latency (baseline </b><b><code>19fc185ec5</code></b><b> vs PR #3831 </b><b><code>42e2b392c7</code></b><b>, including first-microbatch refresh, </b><b><code>fuse_wgrad_accumulation=False</code></b><b>)</b>:

- <b>Linear MXFP8 (</b><b><code>8192 -&gt; 8192</code></b><b>)</b>: eager 1024 tok <code>1.704 -&gt; 1.673 ms</code> (<code>-30.5 us</code>, <code>-1.79%</code>); eager 8192 tok <code>8.193 -&gt; 8.144 ms</code> (<code>-49.3 us</code>, <code>-0.60%</code>); CUDA graph 1024 tok <code>1.604 -&gt; 1.589 ms</code> (<code>-14.7 us</code>, <code>-0.92%</code>); CUDA graph 8192 tok <code>8.177 -&gt; 8.174 ms</code> (<code>-2.3 us</code>, <code>-0.03%</code>).
- <b>GroupedLinear split-quantize MXFP8 (8 experts, </b><b><code>7168 -&gt; 4096</code></b><b>)</b>: eager 1024 tok <code>4.160 -&gt; 4.109 ms</code> (<code>-51.2 us</code>, <code>-1.23%</code>); eager 8192 tok <code>6.331 -&gt; 6.296 ms</code> (<code>-35.4 us</code>, <code>-0.56%</code>); CUDA graph 1024 tok <code>3.353 -&gt; 3.318 ms</code> (<code>-35.2 us</code>, <code>-1.05%</code>); CUDA graph 8192 tok <code>6.079 -&gt; 6.039 ms</code> (<code>-40.1 us</code>, <code>-0.66%</code>).
- <b>GroupedLinear </b><b><code>GroupedTensor</code></b><b> MXFP8 (8 experts, </b><b><code>7168 -&gt; 4096</code></b><b>)</b>:
  - Per-expert: eager 1024 tok <code>3.617 -&gt; 3.577 ms</code> (<code>-40.1 us</code>, <code>-1.11%</code>); eager 8192 tok <code>6.194 -&gt; 6.145 ms</code> (<code>-49.3 us</code>, <code>-0.80%</code>); CUDA graph 1024 tok <code>3.452 -&gt; 3.414 ms</code> (<code>-38.8 us</code>, <code>-1.12%</code>); CUDA graph 8192 tok <code>6.115 -&gt; 6.059 ms</code> (<code>-55.9 us</code>, <code>-0.91%</code>).
  - Single <code>GroupedTensor</code>: eager 1024 tok <code>3.583 -&gt; 3.504 ms</code> (<code>-78.5 us</code>, <code>-2.19%</code>); eager 8192 tok <code>6.181 -&gt; 6.063 ms</code> (<code>-117.6 us</code>, <code>-1.90%</code>); CUDA graph 1024 tok <code>3.454 -&gt; 3.396 ms</code> (<code>-58.3 us</code>, <code>-1.69%</code>); CUDA graph 8192 tok <code>6.109 -&gt; 6.035 ms</code> (<code>-74.0 us</code>, <code>-1.21%</code>).
- <b>NVFP4 CUDA graph (2D weights)</b>: Linear (<code>7168 -&gt; 4096</code>, 256 tok) <code>537.01 -&gt; 519.09 us</code> (<code>-17.92 us</code>, <code>-3.34%</code>); GroupedLinear <code>GroupedTensor</code> (2 experts, <code>7168 -&gt; 4096</code>, 512 tok): per-expert 1D <code>1090.04 -&gt; 1065.26 us</code> (<code>-24.78 us</code>, <code>-2.27%</code>), per-expert 2D <code>1090.30 -&gt; 1064.86 us</code> (<code>-25.44 us</code>, <code>-2.33%</code>), single <code>GroupedTensor</code> 1D <code>1083.04 -&gt; 1059.71 us</code> (<code>-23.33 us</code>, <code>-2.15%</code>), single <code>GroupedTensor</code> 2D <code>1082.72 -&gt; 1059.10 us</code> (<code>-23.62 us</code>, <code>-2.18%</code>).

<b>Not disclosed / evaluation boundaries</b>:

- Isolated swizzle-kernel microbenchmark timing (measurements include full 4-microbatch fwd/bwd interval plus the first-microbatch refresh).
- Exact HBM byte overhead of module-resident cached <code>scale_inv</code> workspaces across deep Transformer stacks.
- End-to-end multi-node LLM training step-time or MFU impact.
- Workspace caching behavior when FSDP or <code>torch.compile</code> custom ops (<code>use_compiled_op</code>) are enabled (both paths explicitly bypass caching).

## Public resources

- Primary PR: [NVIDIA/TransformerEngine#3831](https://github.com/NVIDIA/TransformerEngine/pull/3831) (merged 2026-12-19, commit <code>f1d2b77</code>)
- Key files: <code>transformer_engine/pytorch/tensor/utils.py</code>, <code>transformer_engine/pytorch/module/base.py</code>, <code>transformer_engine/pytorch/module/linear.py</code>, <code>transformer_engine/pytorch/module/layernorm_linear.py</code>, <code>transformer_engine/pytorch/module/layernorm_mlp.py</code>, <code>transformer_engine/pytorch/module/grouped_linear.py</code>, <code>transformer_engine/common/include/transformer_engine/swizzle.h</code>, <code>transformer_engine/common/swizzle/swizzle.cu</code>, <code>transformer_engine/pytorch/csrc/extensions/swizzle.cpp</code>

## Relationship to existing entries

- Extends <mention url="https://app.notion.com/p/40095647fb2a81418b3bee458a220be6">Grouped FP8 block-scaling GEMM on Blackwell via MXFP8 scale broadcast (TE GroupedLinear)</mention> and <mention url="https://app.notion.com/p/41395647fb2a8196b4e2dbd28f219737">Fused grouped MXFP8 requantization (rowwise→columnwise in one TMA pass for FP8-dispatched MoE inputs)</mention> by eliminating repeated weight-scale swizzling across accumulation microbatches in dense and MoE <code>GroupedLinear</code> modules.
- Complements <mention url="https://app.notion.com/p/41795647fb2a810aa8fbd4573dd34995">NVFP4 amax carry-over for recomputed MoE fc2 input (row-only forward cast + forward amax reused in backward, TE fused GroupedMLP)</mention>, which carries over activation amax across checkpoint recomputation, whereas PR #3831 caches GEMM-swizzled weight workspaces across microbatches.
- Contrasts with <mention url="https://app.notion.com/p/40295647fb2a81e9b68bf3eaef84da0c">Phase-scoped MXFP8 plane gathering in Megatron-FSDP v2 (rowwise for forward, columnwise for backward)</mention> and <mention url="https://app.notion.com/p/41895647fb2a81bfa996ea1c1dd38408">Row-scaled NVFP4 for MoE grouped GEMM and the EP wire (per-token FP32 outer scale, unit-scale GEMM + epilogue, MCore 'nvfp4' dispatch/combine-bwd dtype)</mention>: PR #3831 explicitly skips FSDP-sharded weights (<code>is_fsdp2</code>, <code>fsdp_group</code>, <code>__fsdp_param__</code>) to avoid caching transient gathered shards.

## Research follow-ups

- [ ] Measure isolated swizzle-kernel fraction vs workspace memory footprint on multi-layer Blackwell Transformer training with <code>fuse_wgrad_accumulation=True</code>.
- [ ] Design lifecycle-managed swizzled weight workspaces compatible with FSDP2/HSDP parameter all-gather streams (<code>is_fsdp2</code>) and <code>use_compiled_op</code> aliasing constraints.
- [ ] Evaluate quantized checkpoint/state-dict serialization when primary weights retain compact scales while module workspaces hold swizzled copies.

## Papers & slides

Companion USENIX-style talk deck (26 logical slides / 31 PDF pages, 17 custom SVG architecture/workflow diagrams + 3 measured matplotlib charts, with Chinese speaker notes):

- <b>Story arc (Plot P1+P3)</b>: Challenges the assumption that primary MXFP8/NVFP4 weights must either be re-swizzled before every GEMM or mutated in place to stay fast across microbatches. Instead, module-owned workspaces cache out-of-place swizzled scale copies across accumulation steps, guarded by data-pointer invalidation, device-side <code>swizzle_is_noop</code> CUDA-graph skipping, and explicit FSDP/compiled-op opt-outs—saving up to <code>3.34%</code> (NVFP4 Linear) and <code>2.19%</code> (MXFP8 single <code>GroupedTensor</code>) per 4-microbatch window.
- <b>GitHub Deck Folder</b>: [2026-12-26-te-cached-gemm-swizzled-scales (branch survey/2026-12-26)](https://github.com/wang-zerui/pretraining-landscape-decks/tree/survey/2026-12-26/decks/infra/2026-12-26-te-cached-gemm-swizzled-scales)

<file source="notion-file-block://44295647-fb2a-81b7-9d51-e1df061f34ab/ad118452-d62b-4e26-9913-d5d8e7ecc62b?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=2026-12-26-te-cached-gemm-swizzled-scales.pptx" />

<pdf source="notion-file-block://44295647-fb2a-8163-acaa-f97379a7e3d1/2723f29e-2884-4b00-a762-6ce5fe56131e?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=2026-12-26-te-cached-gemm-swizzled-scales.pdf" />

<image source="notion-file-block://44295647-fb2a-811a-8034-ce0c9f4dfe06/b00479e3-ad6d-4d24-a11f-931ca27c299a?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d1_01_hook.svg">
Cached GEMM-swizzled scale workspaces across microbatches
</image>

<image source="notion-file-block://44295647-fb2a-81e1-b1f9-c39ffb11d672/feed2764-1623-457f-b997-3b78c0723fde?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d1_02_bg_scales.svg">
Compact vs Blackwell GEMM-swizzled block-scale layout
</image>

<image source="notion-file-block://44295647-fb2a-81f7-ad7b-dc56624fb2b4/015bfa1a-6ec4-4dfa-8a55-d875b335fc89?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d1_03_toy_weights.svg">
Running example dense MXFP8, grouped MoE, and NVFP4 weights
</image>

<image source="notion-file-block://44295647-fb2a-81a8-a200-d716409936ac/6642f0e8-b20d-4427-ad8f-f3a8f2a552ce?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d1_04_suitor_inplace.svg">
Suitor 1 rejected: in-place scale swizzle corrupts primary weight layout
</image>

<image source="notion-file-block://44295647-fb2a-81fc-b60c-e3ea547b8d98/d5d5a0e1-a2f3-41fc-b406-50c72cb153d2?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d1_05_suitor_gemm.svg">
Suitor 2 rejected: per-GEMM swizzle repeats layout transform on every microbatch
</image>

<image source="notion-file-block://44295647-fb2a-81b0-84a9-f59bef051f35/b9a498c0-7856-4f37-a785-da89aa7d133d?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d1_06_suitor_graph.svg">
Suitor 3 rejected: eager host branching breaks CUDA graph replay
</image>

<image source="notion-file-block://44295647-fb2a-810b-9db5-ee0b3da6d0c9/2de6c8e7-6550-4b04-9a56-ce43e0d9b300?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d1_07_villain.svg">
Root cause: compact primary weights vs swizzled Blackwell GEMM inputs
</image>

<image source="notion-file-block://44295647-fb2a-81e9-97ce-f3d202c64e2e/27a3bdd2-1005-415c-92d6-72d8fe2e1a73?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d1_08_dark.svg">
Dilemma between primary weight integrity and repeated scale swizzling
</image>

<image source="notion-file-block://44295647-fb2a-8103-88d4-e3373e71b3b3/a0d9aa49-bee7-44e2-8660-161b7c0bdbd6?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d1_09_insight.svg">
Core insight: module-owned workspaces with pointer invalidation and noop refresh
</image>

<image source="notion-file-block://44295647-fb2a-81c2-9409-cc49884d67c2/0d7d19b4-2e6e-44e8-a819-d0957b192ad5?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d1_10_overview.svg">
End-to-end architecture across TE modules, Python helpers, and CUDA noop kernels
</image>

<image source="notion-file-block://44295647-fb2a-8133-bda6-c9c7aa91da6c/c2211a30-8a97-40f9-b1e8-efe14f3fa4b6?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d1_11_q1_problem.svg">
Challenge 1: reusing swizzled scales without mutating primary weights or missing refreshes
</image>

<image source="notion-file-block://44295647-fb2a-810c-a3e8-f7501e30af69/d199cb77-2103-469f-85ea-9e00d3b4504f?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d1_12_q1_mech_s3.svg">
Mechanism 1: module workspaces with pointer checks and out-of-place scale copy
</image>

<image source="notion-file-block://44295647-fb2a-8181-9e7a-fa9312f39f6f/aad3f86d-c5f5-48b5-9736-141bda08b3f4?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d1_13_q2_problem.svg">
Challenge 2: CUDA graph capture cannot branch on Python is\_first\_microbatch
</image>

<image source="notion-file-block://44295647-fb2a-818c-9a85-ce43de966272/6eefe8a4-7bbd-4e6e-b696-e54b2b51456d?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d1_14_q2_mech_s3.svg">
Mechanism 2: skip\_fp8\_weight\_update\_tensor and device-side swizzle\_is\_noop guard
</image>

<image source="notion-file-block://44295647-fb2a-817d-bdca-dd70b2bba1f2/47219204-c764-4d65-ae17-2e896c9e0b32?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d1_15_q3_problem.svg">
Challenge 3: grouped MoE tensors, FSDP shards, compiled ops, and 1D NVFP4 weights
</image>

<image source="notion-file-block://44295647-fb2a-8143-9827-c1ccb6c6e214/79bd8fe1-aab5-4297-a731-b2307ec1aeb6?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d1_16_q3_mech_s2.svg">
Mechanism 3: grouped swizzle cache and explicit FSDP/compiled-op opt-outs
</image>

<image source="notion-file-block://44295647-fb2a-815a-a4a5-d935bf28405e/a642ed26-a087-469c-98cf-bee96d9bfa94?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d1_17_together.svg">
Complete 4-microbatch timeline across eager, CUDA graph, and grouped weights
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
