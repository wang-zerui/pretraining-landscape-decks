# Ascend 950 Stage-1 training stack & persistent 2D-UB Triton kv_round for DeepSeek-V4.1 (VeOmni)

URL: https://app.notion.com/p/44495647fb2a81f2abd2d07adb2bbac7?pvs=204

Here is the result of "fetch" for the Page with URL https://app.notion.com/p/44495647fb2a81f2abd2d07adb2bbac7 as of 2026-12-28T18:30:50.366Z:
<page url="https://app.notion.com/p/44495647fb2a81f2abd2d07adb2bbac7">
<ancestor-path>
<parent-data-source url="collection://ca8e198a-c473-4a1e-9548-62b56f47ff92" name="🏗️ Industrial Pretraining Architecture & Infra Tech Landscape (2026)"/>
<ancestor-2-database url="https://app.notion.com/p/76eec04f21284f68b8fa4d54ff512573" title=""/>
</ancestor-path>
<properties>
{"Category":"Low-Precision & Quantization","Core Mechanism":"Splits VeOmni DeepSeek-V4.1 quantization and Stage-1 kernels across CUDA and Ascend NPU backends (PR #1686, commit 18973f4, folding #1627). Persistent 2D-UB tiled Triton kv\\_round (\\_triton\\_kernels\\_[asc.py](http://asc.py)) queries \\_get\\_num\\_vector\\_cores() and \\_get\\_ubuf\\_size\\_bytes() to cap tiles under multibuffer=True while preserving bitwise -0.0 signbits, NaN propagation, UE8M0/E4M3 scales, and RNE E2M1 grids; lazy-dispatched TileLang Ascend QAT (quant\\_[asc.py](http://asc.py)) enforces 32-byte DMA alignment and uint32 \\_abs\\_fp32\\_bits NaN-safe amax reductions via T.SimtVF; and modeling\\_deepseek\\_[v41.py](http://v41.py) stamps \\_unit\\_stride\\_slices = True alongside TileLang adapters for mhc, gated\\_mlp, engram/gate, moe\\_router, and CANN sparse\\_flash\\_mla / RoPE (supporting CP=16, EP=32, emb=128).","Granularity":"Technique","Impact / Measured Results":"On Ascend 950PR (seq=8192, bf16): Triton 2D-UB kv\\_round achieves FP8 window KV (8192x8x256, bs=32) 2.375 ms -> 0.213 ms (11.1x, 315.0 GB/s), FP4 compressed KV (8192x512, bs=16, e4m3) 0.368 ms -> 0.066 ms (5.6x, 255.6 GB/s), FP4 indexer K (8192x128, bs=32, ue8m0) 0.255 ms -> 0.024 ms (10.6x, 174.8 GB/s), and FP4 indexer Q (8192x32x128, bs=32, ue8m0) 3.879 ms -> 0.401 ms (9.7x, 334.9 GB/s). End-to-end 64x Ascend 950DT SFT (40-layer DeepSeek-V4.1-Flash, CANN 9.3.0, 50 steps): train/loss 2.6028 -> 0.4230, val/loss min 1.7226, flat 76.75 GiB allocated HBM; 4-layer QAT + CANN RoPE (5 steps): 14.5589 -> 12.5052; unit tests 21 passed, 8 skipped, 0 failed plus bitwise NPU parity. Not disclosed: 910B/C kv\\_round latency, isolated TileLang QAT kernel TFLOPS/latency, 64x 950DT step time vs GPU cluster, or inference generation graph.","Layer":"Training Infra","Maturity":"Open-source available","Parent Library / Framework":["https://app.notion.com/p/9b9145984b6a433abf69f32d2c06db67"],"Reference":"https://github.com/ByteDance-Seed/VeOmni/pull/1686","Source":["VeOmni","DeepSeek V4"],"Technique":"Ascend 950 Stage-1 training stack & persistent 2D-UB Triton kv\\_round for DeepSeek-V4.1 (VeOmni)","url":"https://app.notion.com/p/44495647fb2a81f2abd2d07adb2bbac7"}
</properties>
<iconMetadata>null</iconMetadata>
<content>
## Core idea

ByteDance-Seed VeOmni PR [#1686](https://github.com/ByteDance-Seed/VeOmni/pull/1686) (merged 2026-12-24, commit <code>18973f4</code>, folding #1627 and rebased on #1633, #1641, #1680, #1545) ports the DeepSeek-V4.1 training stack and quantization kernels to Huawei Ascend 950 NPUs alongside CUDA. Rather than running slow eager quantize-dequantize fallbacks or importing CUDA-only kernels, it splits <code>kv_round</code> and TileLang QAT into backend-dispatched NPU kernels that size tiles directly to hardware Unified Buffer (UB) limits and DMA alignment rules.

Three Stage-1 mechanisms deliver end-to-end NPU training parity:

1. <b>Persistent 2D-UB tiled Triton </b><b><code>kv_round</code></b><b> (</b><b><code>_triton_kernels_asc.py</code></b><b>)</b>: Splits <code>veomni/ops/kernels/kv_round/</code> into CUDA vs Ascend backends (<code>standard</code>, <code>deepseek_v4</code>, <code>fp4</code>). The Ascend kernel queries hardware resources via <code>_get_num_vector_cores()</code> and <code>_get_ubuf_size_bytes()</code> (defaulting 910B/C to <code>_ASCEND_910B_UB_BYTES = 192 * 1024</code>), uses <code>_select_groups_per_tile</code> to cap 192 KiB chips to 2048/1024 elems (FP8 contig/strided) and 1024/512 elems (FP4) under <code>multibuffer=True</code> while scaling larger-UB Ascend 950 chips to 4096/8192/2048 elems, and runs a persistent grid <code>min(total_tiles, num_cores)</code> with <code>_triton_round_e4m3_bits</code> preserving <code>-0.0</code> signbits, NaN propagation, UE8M0/E4M3 scales, and RNE E2M1 grids.
2. <b>TileLang Ascend QAT with DMA-aligned UB & bitwise amax (</b><b><code>quant_asc.py</code></b><b>)</b>: Dispatches behind lazy facade <code>quant.py</code> (to avoid NPU/CUDA import clashes), budgets <code>_ROW_UB_BUDGET_BYTES = 32768</code> and <code>_BLOCK_UB_BUDGET_BYTES = 98304</code> via <code>_select_row_tile_groups</code>, enables fast <code>T.copy</code> DMA only when 32-byte aligned (<code>% 32 == 0</code>), and replaces float comparisons with <code>_abs_fp32_bits</code> (<code>&amp; 0x7FFFFFFF</code>) so monotonic <code>uint32</code> <code>T.max</code> propagates IEEE-754 NaNs (<code>&gt; 0x7F800000</code>). Provides <code>act_quant</code>, <code>fp8_weight_quant</code> (128x128), and <code>fp4_act_quant</code> (<code>float4_e2m1fn_x2</code> + <code>float8_e8m0fnu</code> via <code>T.SimtVF</code>).
3. <b>Unit-stride CANN sparse MLA & TileKernels Stage-1 ops (</b><b><code>modeling_deepseek_v41.py</code></b><b>)</b>: Stamps <code>full_position_ids._sequence_slices</code> and <code>_unit_stride_slices = True</code> (from <code>packed_sequence_slices</code> or <code>pos0 == 0</code> scan) so CANN <code>sparse_flash_mla</code> and DSA indexer execute <code>_cann_causal_runs</code> without falling back to eager; wires TileLang adapters for <code>mhc</code>, <code>gated_mlp/standard</code>, <code>engram/gate</code> (inverted <code>image_token_mask</code>, requiring <code>hc_mult == 4</code>, <code>hidden_size % 128 == 0</code>), and <code>moe_router/deepseek_v41</code> alongside CANN RoPE and unweighted <code>torch_npu.npu_rms_norm</code>, supporting <code>CP=16</code>, <code>EP=32</code>, <code>emb=128</code> (<code>extra_parallel_only: true</code>).

## Impact & evaluation boundaries

<b>Ascend 950PR Triton </b><b><code>kv_round</code></b><b> microbenchmarks (</b><b><code>seq=8192</code></b><b>, </b><b><code>bf16</code></b><b>)</b>:

- <b>FP8 window KV (</b><b><code>8192x8x256, bs=32</code></b><b>)</b>: <code>2.375 ms -&gt; 0.213 ms</code> (<b>11.1x</b> speedup, <code>315.0 GB/s</code>).
- <b>FP4 compressed KV (</b><b><code>8192x512, bs=16, e4m3</code></b><b>)</b>: <code>0.368 ms -&gt; 0.066 ms</code> (<b>5.6x</b> speedup, <code>255.6 GB/s</code>).
- <b>FP4 indexer K (</b><b><code>8192x128, bs=32, ue8m0</code></b><b>)</b>: <code>0.255 ms -&gt; 0.024 ms</code> (<b>10.6x</b> speedup, <code>174.8 GB/s</code>).
- <b>FP4 indexer Q (</b><b><code>8192x32x128, bs=32, ue8m0</code></b><b>)</b>: <code>3.879 ms -&gt; 0.401 ms</code> (<b>9.7x</b> speedup, <code>334.9 GB/s</code>).

<b>64x Ascend 950DT end-to-end training & correctness</b>:

- <b>40-layer DeepSeek-V4.1-Flash SFT (CANN 9.3.0 + CANN RoPE + Stage-1 kernels, 50 steps)</b>: <code>train/loss</code> converges <code>2.6028 -&gt; 0.4230</code>, <code>val/loss</code> min <code>1.7226</code>, with flat <code>76.75 GiB</code> allocated HBM.
- <b>4-layer QAT + CANN RoPE smoke run (</b><b><code>linear/gated_mlp=qat</code></b><b>, </b><b><code>moe=qat(fp4)</code></b><b>, </b><b><code>kv_round=triton</code></b><b>, 5 steps)</b>: loss drops <code>14.5589 -&gt; 12.5052</code>.
- <b>Test suite & parity</b>: <code>test_deepseek_v41.py</code> and <code>test_deepseek_v41_chat_template.py</code> report 21 passed, 8 skipped, 0 failed; NPU parity tests match CPU/eager bitwise (<code>-0.0</code> and NaN edge cases).

<b>Not disclosed / evaluation boundaries</b>:

- Ascend 910B/C <code>kv_round</code> latency numbers (only tile caps are codified).
- Isolated TileLang Ascend QAT kernel latency or TFLOPS outside the 5-step smoke test.
- 64x Ascend 950DT step time compared against an equivalent GPU cluster.
- Inference generation graph (none shipped yet; Stage-1 covers SFT/RL training and HF FP4/FP8 export).

## Public resources

- Primary PR: [ByteDance-Seed/VeOmni#1686](https://github.com/ByteDance-Seed/VeOmni/pull/1686) (merged 2026-12-24, commit <code>18973f4</code>)
- Key implementation & doc files: <code>veomni/ops/kernels/kv_round/_triton_kernels_asc.py</code>, <code>veomni/ops/kernels/kv_round/__init__.py</code>, <code>veomni/ops/qat/quant_asc.py</code>, <code>veomni/ops/kernels/dsa/vendor/npu_sparse_flash_mla.py</code>, <code>veomni/ops/kernels/engram/gate/tilelang.py</code>, <code>veomni/ops/kernels/gated_mlp/standard/tilelang.py</code>, <code>veomni/ops/kernels/moe_router/__init__.py</code>, <code>veomni/models/transformers/deepseek_v41/modeling_deepseek_v41.py</code>, <code>tests/ops/kv_round/test_kv_round.py</code>, <code>docs/seed_omni/models/deepseek_v41_flash.md</code>

## Relationship to existing entries

- Extends container <mention url="https://app.notion.com/p/9b9145984b6a433abf69f32d2c06db67">VeOmni (model-centric omni-modal training framework)</mention> with Ascend 950 NPU kernel backends, complementing prior GPU-side VeOmni optimizations such as <mention url="https://app.notion.com/p/44295647fb2a81399585ffe0ac1bb5fa">Single-pass forward & fused backward for batch-invariant RMSNorm (VeOmni)</mention> and <mention url="https://app.notion.com/p/22c7e2d5f253481981afb6c6ee06e3f5">TileLang DSL + batch-invariant deterministic kernels</mention>.
- Complements Ascend ecosystem deployment patterns in [https://app.notion.com/p/38d6d033f1b943b3b79615c208f4f0a2e](https://app.notion.com/p/38d6d033f1b943b3b79615c208f4f0a2e) and <mention url="https://app.notion.com/p/5926e0ea48474805988cb4d1419bac18">Ascend · super-operator fusion (MLAPO / Sparse FA / MoE Mega-Fusion)</mention>, while advancing DeepSeek-V4 kernel support (<mention url="https://app.notion.com/p/3fe95647fb2a8197a405d13a4922a373">Packed THD context parallelism for DeepSeek-V4 hybrid attention (boundary exchange + gathered compressed KV)</mention>, <mention url="https://app.notion.com/p/0bb7a1acbf924329aab698ccc8c5ffee">Mega Gate / Mega mHC fused kernels</mention>) onto NPU hardware.

## Research follow-ups

- [ ] Benchmark isolated TileLang Ascend QAT (<code>act_quant</code>, <code>fp8_weight_quant</code>, <code>fp4_act_quant</code>) latency and compare against Triton-Ascend vs native CANN quant ops on Ascend 950DT.
- [ ] Compare 64x Ascend 950DT 40-layer DeepSeek-V4.1-Flash step time and MFU against H100/B200 clusters at matching <code>CP=16, EP=32</code> configs.
- [ ] Track Stage-2 Ascend 950 work for DeepSeek-V4.1 generation/inference graphs and full multi-step QAT convergence curves.

## Papers & slides

Companion USENIX-style talk deck (25 logical slides / 29 PDF pages, 17 custom SVG architecture/workflow diagrams + 3 measured matplotlib charts, with Chinese speaker notes):

- <b>Story arc (Plot P2)</b>: Shows how GPU Triton/TileLang kernels silently fall back to eager execution or overflow Ascend's small Unified Buffer unless re-architected around chip resource queries (<code>_get_ubuf_size_bytes</code>, <code>_get_num_vector_cores</code>), 32-byte DMA alignment, bitwise IEEE-754 <code>uint32</code> amax propagation, and unit-stride packed DSA slices—yielding 5.6x–11.1x <code>kv_round</code> speedups on Ascend 950PR and 50-step convergence at flat <code>76.75 GiB</code> HBM on 64x Ascend 950DT.
- <b>GitHub Deck Folder</b>: [2026-12-28-veomni-ascend950-kv-round-qat (branch survey/2026-12-28)](https://github.com/wang-zerui/pretraining-landscape-decks/tree/survey/2026-12-28/decks/infra/2026-12-28-veomni-ascend950-kv-round-qat)

<file source="notion-file-block://44495647-fb2a-8109-89e5-c6b39ad48cff/ee33e9b6-2f26-43ba-bc4f-5ab50506d362?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=2026-12-28-veomni-ascend950-kv-round-qat.pptx" />

<pdf source="notion-file-block://44495647-fb2a-81dc-aea2-e0186b2cd1dd/c3b6166d-8734-435b-b0a6-0d7df58d9076?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=2026-12-28-veomni-ascend950-kv-round-qat.pdf" />

<image source="notion-file-block://44495647-fb2a-81c8-b5c9-df160341041a/50054541-aa5c-4688-abb2-74867b8883e3?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d1_01_hook.svg">
Ascend 950PR kv\_round delivers 5.6x-11.1x speedup and 64x 950DT SFT converges cleanly at 76.75 GiB HBM
</image>

<image source="notion-file-block://44495647-fb2a-8160-81f0-db21df58942e/433fc8a9-0aa9-4b44-b0f0-1c0cd14b4271?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d1_02_bg_toy.svg">
Running example: DeepSeek-V4.1 layer quantization and DSA paths on 64x Ascend 950DT
</image>

<image source="notion-file-block://44495647-fb2a-81e0-a188-f658a977ccfb/5acb4bac-2d71-4f61-9143-be1634f52fb4?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d1_03_bg_ub.svg">
Background: Ascend NPU Unified Buffer (UB) hierarchy, 32-byte DMA constraint, and multi-buffering
</image>

<image source="notion-file-block://44495647-fb2a-81af-ad09-d4ab643736dc/e03de0f5-09d8-4dbf-98e7-293ebf4fbdef?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d1_04_suitor_eager.svg">
Suitor 1 rejected: eager PyTorch quantize-dequantize fallback bottleneck
</image>

<image source="notion-file-block://44495647-fb2a-818e-9ceb-e7eb54272767/516b9543-554c-4460-90cf-84e233f9c706?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d1_05_suitor_gputile.svg">
Suitor 2 rejected: naive GPU-sized Triton/TileLang tiles overflow UB and miss 32B DMA alignment
</image>

<image source="notion-file-block://44495647-fb2a-8159-b46f-d419c66f3e91/095114b9-20cc-4dc7-9f51-43f3eef7499d?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d1_06_villain.svg">
Structural villain: GPU-centric tiling & CUDA/CANN metadata mismatches
</image>

<image source="notion-file-block://44495647-fb2a-815e-8c9a-f1cd58445155/7bc1f2b1-e0f3-4223-b287-fc9ef0a6121a?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d1_07_dark.svg">
Design tension between UB footprint / DMA alignment and bitwise CPU/GPU parity
</image>

<image source="notion-file-block://44495647-fb2a-814c-b2dd-ee770fc1a224/7abecfd3-2ef9-4fd4-a9cf-22bf49796c08?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d1_08_insight.svg">
Core insight: query chip resources dynamically and enforce bitwise NPU parity rules
</image>

<image source="notion-file-block://44495647-fb2a-8127-9498-c439971b7987/4d1da305-de51-4196-af39-307ee58ce3aa?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d1_09_overview.svg">
Stage-1 Ascend 950 VeOmni architecture overview across Triton, TileLang, and CANN
</image>

<image source="notion-file-block://44495647-fb2a-81a6-a448-c1c46cdf0b56/6aaa91db-4978-4229-ae27-13057cf5812a?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d1_10_q1_problem.svg">
Quest 1 problem: balancing kv\_round multibuffer=True UB footprint vs bitwise -0.0 / NaN parity
</image>

<image source="notion-file-block://44495647-fb2a-81ae-8b9b-c422b3771bf2/820be975-6144-4abc-9fb2-eb7e2713069a?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d1_11_q1_mech_s3.svg">
Mechanism 1: persistent 2D-UB tiled Triton kv\_round with hardware-queried tiles
</image>

<image source="notion-file-block://44495647-fb2a-815e-a505-ea3432a42196/08ced848-cc83-4a12-9691-8f12255794b0?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d1_12_q2_problem.svg">
Quest 2 problem: unaligned DMA copies and fast-math float NaN dropping in Ascend QAT
</image>

<image source="notion-file-block://44495647-fb2a-81c5-8bfb-c665a4737b3c/b2c0c2c0-021e-4fdc-9fab-19028e92f491?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d1_13_q2_mech_s2.svg">
Mechanism 2: TileLang Ascend QAT with 32B DMA alignment and uint32 \_abs\_fp32\_bits amax
</image>

<image source="notion-file-block://44495647-fb2a-81b1-ae37-d0a78daa9f38/eeaeb952-a165-4f5a-bc0a-cad1a40959cc?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d1_14_q3_problem.svg">
Quest 3 problem: packed sequences lacking unit-stride markers fall back to eager DSA
</image>

<image source="notion-file-block://44495647-fb2a-81a4-8cef-daaf79f3060e/16d33c94-7b08-4ea9-a59e-5b3445648b2d?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d1_15_q3_mech_s2.svg">
Mechanism 3: unit-stride CANN sparse MLA markers and TileKernels Stage-1 operator adapters
</image>

<image source="notion-file-block://44495647-fb2a-81b8-ab07-cc9573ccc4bd/cfa8696c-e935-4462-8003-e45615f42c6b?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d1_16_together.svg">
Putting it together: 40L DeepSeek-V4.1-Flash layer pipeline on 64x Ascend 950DT
</image>

<image source="notion-file-block://44495647-fb2a-8193-8a22-c5c419ebc151/e518fcce-0aee-4dec-a119-2b4eda6dd99c?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d1_17_limits.svg">
Evaluation boundaries, fallback paths, and undisclosed metrics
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
