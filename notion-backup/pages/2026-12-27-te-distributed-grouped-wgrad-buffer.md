# Direct grad_buffer() write for distributed-weight grouped wgrads (TE GroupedLinear / GroupedMLP)

URL: https://app.notion.com/p/44395647fb2a81e294e5f68c4e827497?pvs=204

Here is the result of "fetch" for the Page with URL https://app.notion.com/p/44395647fb2a81e294e5f68c4e827497 as of 2026-12-27T18:31:28.412Z:
<page url="https://app.notion.com/p/44395647fb2a81e294e5f68c4e827497">
<ancestor-path>
<parent-data-source url="collection://ca8e198a-c473-4a1e-9548-62b56f47ff92" name="🏗️ Industrial Pretraining Architecture & Infra Tech Landscape (2026)"/>
<ancestor-2-database url="https://app.notion.com/p/76eec04f21284f68b8fa4d54ff512573" title=""/>
</ancestor-path>
<properties>
{"Category":"Memory & Offload Scheduling","Core Mechanism":"Extracts Megatron-FSDP distributed parameter gradient buckets (param.grad\\_buffer()) and accumulation flags ahead of grouped wgrad GEMMs via get\\_main\\_grad\\_from\\_param, get\\_main\\_grad\\_buffers\\_for\\_group, and get\\_accumulate\\_flag\\_in\\_param in transformer\\_engine/pytorch/ops/\\_[common.py](http://common.py) (PR #4101, commit 5e2fd80). Both GroupedLinear (\\_fuser\\_backward, \\_fuser\\_backward\\_grouped\\_tensor) and fused GroupedMLP (\\_prepare\\_weight\\_grad across fc1 and fc2) pass persistent destination buffers and accumulate flags directly into general\\_grouped\\_gemm and return grad\\_weight = None to skip scratch allocations and post-GEMM D2D copies.","Granularity":"Technique","Impact / Measured Results":"On 64x GB300 NVFP4 82-layer hybrid MoE (MoonEP, full-iteration CUDA graph, 250 iters, nsys + ntrace): eliminates \\~67 GiB/iter expert wgrad D2D copies, dropping total D2D from 79.10 to 12.19 GiB/iter (derived: -66.91 GiB/iter, -84.6% / 6.49x) and exposed D2D from 5.02 to 0.91 ms/iter (derived: -4.11 ms/iter, -81.9% / 5.52x); steady-state p50 step time improves \\~23 ms (\\~1.0% throughput) with 0 extra allocated HBM; iter-1 loss and grad norm bit-consistent, black --check passed, pylint 10.00/10. Not disclosed: baseline absolute p50 step time in ms, GroupedLinear vs GroupedMLP split, BF16/MXFP8 cluster numbers, or eager vs CUDA-graph delta.","Layer":"Training Infra","Maturity":"Open-source available","Reference":"https://github.com/NVIDIA/TransformerEngine/pull/4101","Source":["TransformerEngine"],"Technique":"Direct grad\\_buffer() write for distributed-weight grouped wgrads (TE GroupedLinear / GroupedMLP)","url":"https://app.notion.com/p/44395647fb2a81e294e5f68c4e827497"}
</properties>
<iconMetadata>null</iconMetadata>
<content>
## Core idea

NVIDIA TransformerEngine PR #4101 (merged 2026-12-17, commit <code>5e2fd80</code> across <code>ops/_common.py</code>, <code>ops/basic/grouped_linear.py</code>, and <code>ops/fused/grouped_mlp.py</code>) eliminates redundant expert weight-gradient D2D copies in fusable MoE layers using Megatron-FSDP distributed weights (<code>grad_buffer()</code>). Previously, backward passes allocated temporary local wgrad tensors, launched grouped GEMMs into scratch memory, and only returned them to autograd to copy and accumulate into persistent distributed gradient buckets. PR #4101 extracts the destination <code>grad_buffer()</code> and accumulation state up front so grouped GEMMs accumulate directly into distributed buckets with zero extra allocated HBM.

Three mechanisms make direct <code>grad_buffer()</code> writes safe across single-tensor, grouped-tensor, and fused-MLP execution paths:

1. <b>Distributed-weight grad buffer & accumulation extraction (</b><b><code>ops/_common.py</code></b><b>)</b>: Helpers <code>get_main_grad_from_param</code>, <code>get_main_grad_buffers_for_group</code>, and <code>get_accumulate_flag_in_param</code> query <code>param.grad_buffer()</code> (for FSDP distributed-weight parameters) and check parameter accumulation flags across each expert weight list, resolving valid per-expert destination buffers plus exact <code>accumulate</code> flags without allocating scratch buffers.
2. <b>Dual-path </b><b><code>GroupedLinear</code></b><b> backward integration (</b><b><code>ops/basic/grouped_linear.py</code></b><b>)</b>: Both the per-expert tensor path (<code>_fuser_backward</code>) and single-tensor grouped path (<code>_fuser_backward_grouped_tensor</code>) pass resolved distributed <code>grad_buffer()</code> destinations and <code>accumulate</code> flags directly to <code>general_grouped_gemm</code> (and handle ungrouped/non-distributed weights via clean fallbacks), allowing Tensor Core epilogues to add directly into persistent FSDP buckets and return <code>grad_weight = None</code> to skip redundant autograd accumulation.
3. <b>Fused </b><b><code>GroupedMLP</code></b><b> double-layer wgrad forwarding (</b><b><code>ops/fused/grouped_mlp.py</code></b><b>)</b>: Updates <code>_prepare_weight_grad</code> to inspect both <code>fc1</code> and <code>fc2</code> weight groups via <code>get_main_grad_buffers_for_group</code>, forwarding distributed <code>grad_buffer()</code> views and <code>accumulate</code> flags into both grouped wgrad GEMMs in CUDA-graph-safe MoE FFN execution (backed by unit tests in <code>test_grouped_mlp.py</code> and <code>test_ops_grouped_linear_distributed_weight.py</code>).

## Impact & evaluation boundaries

<b>Cluster benchmark (64x GB300 NVFP4, 82-layer hybrid MoE, MoonEP, full-iteration CUDA graph, 250 iterations, </b><b><code>nsys</code></b><b> + </b><b><code>ntrace</code></b><b>)</b>:

- <b>Expert wgrad D2D elimination</b>: Eliminates <code>~67 GiB/iter</code> of expert wgrad D2D copies across the 82-layer model.
- <b>Total D2D traffic</b>: Drops from <code>79.10 GiB/iter</code> to <code>12.19 GiB/iter</code> (derived: <code>-66.91 GiB/iter</code>, <code>-84.6%</code> / <code>6.49x</code> reduction).
- <b>Exposed D2D duration</b>: Drops from <code>5.02 ms/iter</code> to <code>0.91 ms/iter</code> (derived: <code>-4.11 ms/iter</code>, <code>-81.9%</code> / <code>5.52x</code> reduction).
- <b>End-to-end step throughput</b>: Steady-state p50 step time improves by <code>~23 ms</code> (<code>~1.0%</code> throughput gain), with <code>0</code> extra allocated HBM.
- <b>Correctness & quality checks</b>: Iteration-1 training loss and grad norm are bit-consistent against baseline; unit coverage in <code>tests/pytorch/test_grouped_mlp.py</code> and <code>tests/pytorch/test_ops_grouped_linear_distributed_weight.py</code>; <code>black --check</code> passed and <code>pylint</code> scored <code>10.00/10</code>.

<b>Not disclosed / evaluation boundaries</b>:

- Baseline absolute steady-state p50 step time in milliseconds (only absolute delta <code>~23 ms</code> and relative <code>~1.0%</code> throughput gain are reported).
- Isolated latency split between <code>GroupedLinear</code> vs fused <code>GroupedMLP</code>.
- BF16 or MXFP8 cluster numbers on the same 82-layer workload.
- Eager-mode vs full-iteration CUDA-graph performance delta.

## Public resources

- Primary PR: [NVIDIA/TransformerEngine#4101](https://github.com/NVIDIA/TransformerEngine/pull/4101) (merged 2026-12-17, commit <code>5e2fd80</code>)
- Key implementation & test files: <code>transformer_engine/pytorch/ops/_common.py</code>, <code>transformer_engine/pytorch/ops/basic/grouped_linear.py</code>, <code>transformer_engine/pytorch/ops/fused/grouped_mlp.py</code>, <code>tests/pytorch/test_grouped_mlp.py</code>, <code>tests/pytorch/test_ops_grouped_linear_distributed_weight.py</code>

## Relationship to existing entries

- Directly targets distributed-weight FSDP communication/bucket lifecycles introduced in <mention url="https://app.notion.com/p/bbdbb22301864a05bcbc8e4097a6b284">Megatron-FSDP / HSDP (with EP support)</mention>, <mention url="https://app.notion.com/p/40295647fb2a81e9b68bf3eaef84da0c">Phase-scoped MXFP8 plane gathering in Megatron-FSDP v2 (rowwise for forward, columnwise for backward)</mention>, and <mention url="https://app.notion.com/p/40d95647fb2a81dc9c5bec3a8f7f129c">DP-outer gradient-reduction overlap in Megatron-FSDP v2 (separate outer_reduction_stream for HSDP / HFSDP)</mention>, ensuring grouped MoE wgrads land in-place inside FSDP <code>grad_buffer()</code> rather than scratch memory.
- Measured on the full-iteration CUDA-graph stack alongside <mention url="https://app.notion.com/p/65b197b767bb4d5c9dc17bbce5c0ca13">MoonEP (perfectly balanced EP communication library)</mention>.
- Complements TE grouped-GEMM and weight-workspace optimizations including <mention url="https://app.notion.com/p/40095647fb2a81418b3bee458a220be6">Grouped FP8 block-scaling GEMM on Blackwell via MXFP8 scale broadcast (TE GroupedLinear)</mention> and <mention url="https://app.notion.com/p/44295647fb2a818cac81ef52351c1028">Cached GEMM-swizzled scales for primary MXFP8/NVFP4 weights (TE weight workspaces + noop refresh)</mention>.

## Research follow-ups

- [ ] Measure isolated <code>GroupedLinear</code> vs fused <code>GroupedMLP</code> D2D savings and exposed-time reduction under eager execution vs full-iteration CUDA graphs.
- [ ] Profile whether eliminating <code>~67 GiB/iter</code> of wgrad D2D traffic unlocks deeper <code>DP-outer</code> / async reduce-scatter overlap or higher HBM headroom for larger batch sizes on GB300 NVFP4.
- [ ] Evaluate extending direct <code>grad_buffer()</code> epilogue writes to quantized <code>GroupedTensor</code> backward paths under MXFP8 as well as NVFP4.

## Papers & slides

Companion USENIX-style talk deck (25 logical slides / 29 PDF pages, 17 custom SVG architecture/workflow diagrams + 3 measured matplotlib charts, with Chinese speaker notes):

- <b>Story arc (Plot P1+P3)</b>: Challenges the standard PyTorch autograd convention where grouped GEMM writes expert weight gradients into temporary scratch memory before copying into Megatron-FSDP buckets. By resolving <code>param.grad_buffer()</code> and accumulation flags in <code>ops/_common.py</code> and wiring both <code>GroupedLinear</code> and fused <code>GroupedMLP</code> backward GEMMs to accumulate directly in-place, TE eliminates <code>~67 GiB/iter</code> of wgrad D2D copies on 64x GB300 (<code>79.10 -> 12.19 GiB/iter</code> total D2D, <code>5.02 -> 0.91 ms/iter</code> exposed) with <code>0</code> extra HBM.
- <b>GitHub Deck Folder</b>: [2026-12-27-te-distributed-grouped-wgrad-buffer (branch survey/2026-12-27)](https://github.com/wang-zerui/pretraining-landscape-decks/tree/survey/2026-12-27/decks/infra/2026-12-27-te-distributed-grouped-wgrad-buffer)

<file source="notion-file-block://44395647-fb2a-8169-b4ba-e2d15d5dd97a/b8127978-3086-4279-a4d9-4e07ae685ab6?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=2026-12-27-te-distributed-grouped-wgrad-buffer.pptx" />

<pdf source="notion-file-block://44395647-fb2a-8190-a3db-d0a0db4c4354/d28622a0-85c1-479b-9d05-3768529670bc?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=2026-12-27-te-distributed-grouped-wgrad-buffer.pdf" />

<image source="notion-file-block://44395647-fb2a-8159-8cb7-f8c4f30aba87/fc929e71-4cc8-443a-904d-d566927bf394?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d1_01_hook.svg">
\~67 GiB/iter hidden D2D tax eliminated via direct grad\_buffer() write
</image>

<image source="notion-file-block://44395647-fb2a-812c-bb8a-ce2439a4488a/e74314e8-b558-4d71-8d06-2c001b7a387e?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d1_02_bg_toy.svg">
Running example: 82-layer hybrid MoE with distributed expert weights on 64x GB300
</image>

<image source="notion-file-block://44395647-fb2a-8123-ae93-e14ccdaf8ff7/2c6156f5-0fdf-40d8-b120-ff0c087059a4?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d1_03_bg_lifecycle.svg">
Distributed weight parameter vs persistent grad\_buffer() bucket lifecycle
</image>

<image source="notion-file-block://44395647-fb2a-8138-bdfc-f5001e272911/14b38504-58f5-4043-ae4e-c77d71cbcbca?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d1_04_suitor_scratch.svg">
Suitor 1 rejected: scratch allocation + autograd copy triggers \~67 GiB/iter D2D
</image>

<image source="notion-file-block://44395647-fb2a-8128-9ed1-e021d8faa29b/5c9668c1-f56d-4a10-a911-5a7465b0a225?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d1_05_suitor_naive.svg">
Suitor 2 rejected: naive pointer swap breaks gradient accumulation & mixed types
</image>

<image source="notion-file-block://44395647-fb2a-8129-b8b8-e2bb0028d1dd/db4cd83a-e7b1-42de-8907-729bfb5d8425?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d1_06_villain.svg">
Root cause: autograd decouples GEMM epilogue from persistent FSDP bucket ownership
</image>

<image source="notion-file-block://44395647-fb2a-8139-b1a2-dee494eea194/9606be24-c8a9-4ae0-9467-9d89ea31e5cd?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d1_07_dark.svg">
Design tension between temporary wgrad HBM tax and accumulation correctness
</image>

<image source="notion-file-block://44395647-fb2a-8102-a9b5-ca868bf06ebf/89d8f300-6572-44ea-9411-c5c0c0990c2f?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d1_08_insight.svg">
Core insight: resolve persistent grad\_buffer() + accumulate flag before GEMM launch
</image>

<image source="notion-file-block://44395647-fb2a-812a-ab6c-e983abcab0db/1671228b-1995-41bf-9fe1-068107acce62?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d1_09_overview.svg">
End-to-end TE ops architecture across \_[common.py](http://common.py), GroupedLinear, and GroupedMLP
</image>

<image source="notion-file-block://44395647-fb2a-81d7-b883-c3ebd5688786/c282c09b-3ee3-43b5-b270-223e2802627b?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d1_10_q1_problem.svg">
Challenge 1: resolving grad\_buffer() and accumulate state for grouped expert parameters
</image>

<image source="notion-file-block://44395647-fb2a-81d0-8f47-e2bfa78e45d7/a2b14ca3-f0c8-45a1-ba81-3dcf8bb64e93?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d1_11_q1_straw.svg">
Strawman rejected: hardcoding single-tensor param.grad fails for grouped/non-dist weights
</image>

<image source="notion-file-block://44395647-fb2a-81f5-b664-d4c407284f57/5991ad04-7f88-43e0-9ec6-5be38ec967b6?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d1_12_q1_mech_s3.svg">
Mechanism 1: get\_main\_grad\_buffers\_for\_group & get\_accumulate\_flag\_in\_param
</image>

<image source="notion-file-block://44395647-fb2a-81bd-b1f3-e2c89e6abede/bde406fb-b885-4a74-92ae-926a56759164?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d1_13_q2_problem.svg">
Challenge 2: wiring both per-expert and GroupedTensor paths cleanly in GroupedLinear
</image>

<image source="notion-file-block://44395647-fb2a-81d3-90dd-d8e27b320ff0/41ec4b00-1332-454c-95fd-97f1c8b65a55?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d1_14_q2_mech_s2.svg">
Mechanism 2: dual-path backward forwarding into general\_grouped\_gemm with grad=None
</image>

<image source="notion-file-block://44395647-fb2a-81b3-aa0f-cdd2ea231aac/6c3ad8bb-48f3-48f1-9363-0af3d04b256f?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d1_15_q3_problem.svg">
Challenge 3: forwarding fc1 and fc2 grad\_buffer() destinations inside fused GroupedMLP
</image>

<image source="notion-file-block://44395647-fb2a-81b1-8ecd-fe0a91da353c/a46589e1-d5d8-45c6-9b4a-e2cda4bc6fd2?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d1_16_q3_mech_s2.svg">
Mechanism 3: \_prepare\_weight\_grad extracting both FFN layers without extra HBM
</image>

<image source="notion-file-block://44395647-fb2a-81c9-91ff-dc0c13e4accb/42170ed8-0025-40b6-b805-f583eb916dd5?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d1_17_together.svg">
Putting it together: 82-layer MoE backward writing directly to grad\_buffer() under CUDA graph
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
