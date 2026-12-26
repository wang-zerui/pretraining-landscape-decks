# Single-pass forward & fused backward for batch-invariant RMSNorm (VeOmni)

URL: https://app.notion.com/p/44295647fb2a81399585ffe0ac1bb5fa?pvs=204

Here is the result of "fetch" for the Page with URL https://app.notion.com/p/44295647fb2a81399585ffe0ac1bb5fa as of 2026-12-26T18:28:06.691Z:
<page url="https://app.notion.com/p/44295647fb2a81399585ffe0ac1bb5fa">
<ancestor-path>
<parent-data-source url="collection://ca8e198a-c473-4a1e-9548-62b56f47ff92" name="🏗️ Industrial Pretraining Architecture & Infra Tech Landscape (2026)"/>
<ancestor-2-database url="https://app.notion.com/p/76eec04f21284f68b8fa4d54ff512573" title=""/>
</ancestor-path>
<properties>
{"Category":"Kernel Fusion & Runtime","Core Mechanism":"VeOmni PR #958 (merged commit 93ff931 in veomni/ops/kernels/rms\\_norm/standard/[triton.py](http://triton.py), registered as rms\\_norm(\"standard\", \"triton\")) pairs a single-pass register-resident Triton forward kernel (\\_rms\\_norm\\_kernel\\_single\\_pass, saving only (x, weight) via \\_Meta(False, eps) and using BLOCK\\_SIZE = next\\_power\\_of\\_2(n\\_cols)) with a fused per-row Triton backward kernel (\\_rms\\_norm\\_bwd\\_kernel / \\_rms\\_norm\\_backward) that recomputes inv\\_rms and normed in registers, writes FP32 prod = go \\* normed and grad\\_input in one launch, and reduces grad\\_weight = prod.sum(0).to(weight.dtype) over the original domain. Kernel warp count (\\_num\\_warps\\_for(block\\_size): 4 if \\<=2048, 8 if \\<=4096, else 16) depends strictly on BLOCK\\_SIZE and never batch size N, preserving bitwise batch invariance. Both single-pass forward and fused backward gate on MAX\\_FUSED\\_COLS = 8192 (plus not [torch.is](http://torch.is)\\_grad\\_enabled() in backward) to clear the 65,536-register SM cliff (512 threads \\* 128 regs on sm\\_70+) and support create\\_graph=True via two-pass BLOCK\\_SIZE=1024 / PyTorch fallbacks.","Granularity":"Technique","Impact / Measured Results":"On H100-SXM-80GB (sm\\_90, torch 2.9.1+cu129, triton 3.5.1, bf16) vs two-pass Triton fwd + PyTorch bwd (baseline bwd = 16-31x fwd with \\~10 launches and \\~6 (N, H) fp32 tensors): forward-only runs \\~0.6x-0.9x at small batch/short seq and up to \\~1.3x at large rows/hidden; combined fwd+bwd achieves \\~1.3x-1.6x (batch=1), \\~1.3x-2.8x (batch=4), and \\~1.2x-4.4x (batch=8) on seqlen 100-200 (hidden 4096/8192/16384), 3.47x at H=7168, B=4, S=512, and 5.64x at H=7168, B=8, S=1024. (The PR sweep also measured 5.94x at H=16384, B=8, S=512 before merged commit 93ff931 lowered MAX\\_FUSED\\_COLS from 16384 to 8192, so H>8192 takes the fallback on main.) Accuracy stays \\<= 1 BF16 ULP (grad\\_input \\<= 3.125e-2, grad\\_weight \\<= 7.8e-3) with bitwise torch.equal invariance across (3, 5) vs 8 splits and 10 passed, 1 deselected H100 tests plus test\\_triton\\_fused\\_backward\\_edge\\_cases. Not disclosed: absolute microsecond latencies per shape, SM100/Blackwell numbers, or end-to-end transformer step percentage.","Layer":"Training Infra","Maturity":"Open-source available","Parent Library / Framework":["https://app.notion.com/p/9b9145984b6a433abf69f32d2c06db67"],"Reference":"https://github.com/ByteDance-Seed/VeOmni/pull/958","Source":["VeOmni"],"Technique":"Single-pass forward & fused backward for batch-invariant RMSNorm (VeOmni)","url":"https://app.notion.com/p/44295647fb2a81399585ffe0ac1bb5fa"}
</properties>
<iconMetadata>null</iconMetadata>
<content>
## Core idea

ByteDance-Seed VeOmni PR #958 (merged commit <code>93ff931</code> in <code>veomni/ops/kernels/rms_norm/standard/triton.py</code>, registered under <code>rms_norm("standard", "triton")</code>) replaces the two-pass <code>BLOCK_SIZE=1024</code> forward loop and unfused \~10-launch PyTorch autograd backward of batch-invariant RMSNorm with a single-pass register-resident Triton forward kernel (<code>_rms_norm_kernel_single_pass</code>) and a fused per-row Triton backward kernel (<code>_rms_norm_bwd_kernel</code> / <code>_rms_norm_backward</code>) whenever hidden width fits within <code>MAX_FUSED_COLS = 8192</code>.

Three design choices preserve bitwise batch invariance while avoiding SM register spills and higher-order autograd breakage:

1. <b>Single-pass register-resident forward (</b><b><code>_rms_norm_kernel_single_pass</code></b><b>)</b>: For <code>n_cols &lt;= MAX_FUSED_COLS</code> (<code>8192</code>, covering shipped LLM hidden sizes up to <code>7168</code>), each CTA loads one entire row once into FP32 registers (<code>BLOCK_SIZE = triton.next_power_of_2(n_cols)</code>), computes <code>inv_rms = rsqrt(mean(x^2) + eps)</code> in registers, and writes <code>y</code> back in one pass while saving only <code>(x, weight)</code> (<code>_Meta(False, eps)</code>) instead of an extra <code>rstd</code> tensor. Rows with <code>n_cols &gt; 8192</code> fall back to the two-pass <code>BLOCK_SIZE=1024</code> <code>_rms_norm_kernel</code> to stay clear of the 65,536-register SM cliff (<code>512 threads * 128 regs = 65536</code> on <code>sm_70+</code>).
2. <b>Fused per-row backward (</b><b><code>_rms_norm_bwd_kernel</code></b><b>)</b>: When <code>not torch.is_grad_enabled() and x.shape[-1] &lt;= MAX_FUSED_COLS</code>, one Triton kernel recomputes <code>inv_rms</code> and <code>normed</code> in registers, writes FP32 <code>prod = go * normed</code> alongside <code>grad_input</code> in one pass, and evaluates <code>grad_weight = prod.sum(0).to(weight.dtype)</code> over the exact original reduction domain—eliminating \~10 backward kernel launches and \~6 <code>(N, H)</code> FP32 intermediates without altering <code>grad_weight</code> numerics. Higher-order autograd (<code>create_graph=True</code>) and <code>H &gt; 8192</code> cleanly route to differentiable PyTorch backward.
3. <b>Batch-agnostic warp sizing (</b><b><code>_num_warps_for</code></b><b>)</b>: Selects <code>4</code> warps for <code>BLOCK_SIZE &lt;= 2048</code>, <code>8</code> for <code>&lt;= 4096</code>, and <code>16</code> otherwise—strictly as a function of hidden width <code>BLOCK_SIZE</code>, never batch row count <code>N</code>—so warp reduction trees remain bitwise identical across arbitrary batch splits such as <code>(3, 5)</code> vs <code>8</code>.

## Impact & evaluation boundaries

<b>H100-SXM-80GB (</b><b><code>sm_90</code></b><b>, </b><b><code>torch 2.9.1+cu129</code></b><b>, </b><b><code>triton 3.5.1</code></b><b>, </b><b><code>bf16</code></b><b>) vs two-pass Triton fwd + PyTorch bwd (PR #958 benchmark sweep)</b>:

- <b>Baseline cost breakdown</b>: In the baseline, PyTorch autograd backward takes <code>16–31x</code> as long as the forward pass (\~10 kernel launches and \~6 full <code>(N, H)</code> FP32 intermediates).
- <b>Forward-only</b>: <code>~0.6x–0.9x</code> at small batch / short sequence lengths, breaks even around <code>~1.0x</code>, and reaches <code>~1.3x</code> at larger row counts / hidden widths.
- <b>Combined fwd+bwd short-sequence sweep (</b><b><code>seqlen 100–200</code></b><b>, </b><b><code>hidden in {4096, 8192, 16384}</code></b><b>)</b>: <code>batch=1</code> achieves <code>~1.3x–1.6x</code>, <code>batch=4</code> achieves <code>~1.3x–2.8x</code>, and <code>batch=8</code> achieves <code>~1.2x–4.4x</code>.
- <b>Combined fwd+bwd large pretraining shapes (</b><b><code>H=7168</code></b><b>)</b>: <code>B=4, S=512</code> speeds up <code>3.47x</code>; <code>B=8, S=1024</code> speeds up <code>5.64x</code>.
- <b>Merged code vs PR benchmark note</b>: The PR sweep (conducted when <code>MAX_FUSED_COLS = 16384</code> in <code>triton_batch_invariant.py</code>) also measured <code>5.94x</code> at <code>H=16384, B=8, S=512</code>; merged commit <code>93ff931</code> lowered <code>MAX_FUSED_COLS</code> to <code>8192</code> in <code>veomni/ops/kernels/rms_norm/standard/triton.py</code> to prevent register spills, so <code>H &gt; 8192</code> routes to the two-pass / PyTorch fallback on <code>main</code>.
- <b>Precision & determinism checks</b>: Parity within <code>&lt;= 1 BF16 ULP</code> (<code>grad_input &lt;= 3.125e-2</code>, <code>grad_weight &lt;= 7.8e-3</code>); exact <code>torch.equal</code> invariance across <code>(3, 5)</code> vs <code>8</code> splits and repeated runs; <code>10 passed, 1 deselected</code> on H100 plus <code>test_triton_fused_backward_edge_cases</code> (strided slice, odd <code>H=153</code>, <code>H &gt; MAX_FUSED_COLS</code>, <code>create_graph=True</code>, and <code>(3, 5)</code> split).

<b>Not disclosed / evaluation boundaries</b>:

- Absolute per-shape kernel latencies in microseconds (only relative speedups are reported).
- Blackwell (<code>sm_100</code>) measurements.
- End-to-end transformer training or RL step-time percentage.

## Public resources

- Primary PR: [ByteDance-Seed/VeOmni#958](https://github.com/ByteDance-Seed/VeOmni/pull/958) (merged 2026-12-25, commit <code>93ff931</code>)
- Key implementation & test files: <code>veomni/ops/kernels/rms_norm/standard/triton.py</code>, <code>tests/ops/rms_norm/test_rms_norm.py</code>

## Relationship to existing entries

- Extends VeOmni's deterministic and Triton kernel stack alongside <mention url="https://app.notion.com/p/41c95647fb2a81168f35d92cd0c05270">One-pass staged SwiGLU backward for VeOmni merged-FC1 MoE experts (one Triton pointwise kernel: register-replayed BF16 rounding + packed [dG | dU] store + in-kernel clamp masks)</mention>, applying register-resident single-pass execution and exact backward fusion to batch-invariant <code>RMSNorm</code>.
- Complements stack-wide bitwise determinism techniques including <mention url="https://app.notion.com/p/22c7e2d5f253481981afb6c6ee06e3f5">TileLang DSL + batch-invariant deterministic kernels</mention>, <mention url="https://app.notion.com/p/42795647fb2a81ad894cde6a90d1ca20">Shard-order TP reductions for batch-invariant forward (fixed rank/shard-order fp32 fold + direct-buffer symmetric-memory pull; batch_invariant_peer_tp_size)</mention>, and <mention url="https://app.notion.com/p/40995647fb2a817ab3d7c995cae8fe6d">Fused batch-invariant MoE unpermute (token-owned rank-tree combine in one Triton kernel)</mention>.

## Research follow-ups

- [ ] Profile end-to-end VeOmni deterministic SFT/RL rollout-plus-train step speedup with fused batch-invariant RMSNorm enabled alongside deterministic attention/GEMMs.
- [ ] Evaluate tiled two-pass fused backward for <code>H = 16384</code> so ultra-wide hidden states avoid both the 65,536-register SM cliff and the \~10-kernel PyTorch backward fallback.
- [ ] Verify whether <code>grad_weight = prod.sum(0)</code> shows variance under tensor-parallel sequence splitting and compare against deterministic segmented column reductions if needed.

## Papers & slides

Companion USENIX-style talk deck (25 logical slides / 30 PDF pages, 16 custom SVG architecture/workflow diagrams + 3 measured matplotlib charts, with Chinese speaker notes):

- <b>Story arc (Plot P1+P3)</b>: Challenges the convention of pairing a two-pass <code>BLOCK_SIZE=1024</code> Triton forward with an eager \~10-launch PyTorch autograd backward (16–31x forward cost). By sizing <code>_num_warps_for(BLOCK_SIZE)</code> strictly by hidden width, keeping shipped LLM widths (<code>H &lt;= 8192</code>) register-resident in a single forward pass and fused backward kernel while safely gating <code>H &gt; 8192</code> and <code>create_graph=True</code>, VeOmni achieves up to <code>5.64x</code> fwd+bwd speedup (<code>H=7168, B=8, S=1024</code>) with exact <code>torch.equal</code> invariance.
- <b>GitHub Deck Folder</b>: [2026-12-26-veomni-batch-invariant-rmsnorm (branch survey/2026-12-26)](https://github.com/wang-zerui/pretraining-landscape-decks/tree/survey/2026-12-26/decks/infra/2026-12-26-veomni-batch-invariant-rmsnorm)

<file source="notion-file-block://44295647-fb2a-813e-8644-cca13bee3a1d/9dee8d07-53c9-4119-80fe-0719e1b9e583?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=2026-12-26-veomni-batch-invariant-rmsnorm.pptx" />

<pdf source="notion-file-block://44295647-fb2a-8197-87a2-f487e816241d/3be7917a-e3fa-49f0-b3d3-c6cf5feff68e?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=2026-12-26-veomni-batch-invariant-rmsnorm.pdf" />

<image source="notion-file-block://44295647-fb2a-81c4-aa1c-e4d02d6b5873/f03dcf55-f579-4d2e-ac3d-17504bcfae66?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d2_01_hook.svg">
Deterministic training and RL rollouts via batch-invariant RMSNorm
</image>

<image source="notion-file-block://44295647-fb2a-818a-b257-fcec907442c3/644508c5-fdd2-419e-88ec-fd55fb81efcd?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d2_02_bg_invariant.svg">
Bitwise batch invariance across whole batch vs split chunks (3 + 5 rows)
</image>

<image source="notion-file-block://44295647-fb2a-818d-bb5f-d7fec88764e6/c4519baf-b19b-4f9d-8089-b026c2df1e9a?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d2_03_toy_shapes.svg">
Running example tensor regimes X\_short, X\_dsv3, and X\_wide
</image>

<image source="notion-file-block://44295647-fb2a-8190-87b4-dd9f3f5fab78/31604dac-d676-49f8-8465-6fdeefc359ac?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d2_04_suitor_autotune.svg">
Suitor 1 rejected: batch-size-tuned warps break bitwise batch invariance
</image>

<image source="notion-file-block://44295647-fb2a-81b8-9290-dad80c0d44fe/f6b46fe8-e85c-498f-be58-b9f4a494328f?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d2_05_suitor_baseline.svg">
Suitor 2 rejected: two-pass BLOCK\_SIZE=1024 forward with PyTorch backward
</image>

<image source="notion-file-block://44295647-fb2a-8137-b45c-c96997c9d103/4d506b37-6e1c-4cef-9bf3-7c4dd9a8bd8c?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d2_06_villain.svg">
Root cause: \~10 backward kernel launches and \~6 FP32 intermediate buffers
</image>

<image source="notion-file-block://44295647-fb2a-8107-bcff-d6a8eb519dbd/9842328d-be4d-4acf-a8c8-93790bbd8719?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d2_07_dark.svg">
Design dilemma between SM register-file cliff and unfused backward cost
</image>

<image source="notion-file-block://44295647-fb2a-81d8-a04c-f9266bae0447/27d2017a-5a83-4205-8539-af4789c472b6?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d2_08_insight.svg">
Core insight: block-keyed single-pass forward and fused per-row backward
</image>

<image source="notion-file-block://44295647-fb2a-8164-99cf-ffd744bbb3f7/0e656754-25b1-4a1c-91ba-985d4830da5c?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d2_09_overview.svg">
VeOmni deterministic RMSNorm dispatch and kernel pipeline
</image>

<image source="notion-file-block://44295647-fb2a-81c7-9c02-c5c70537d41c/647e7d32-2313-4bc6-acba-dc04da33e518?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d2_10_q1_problem.svg">
Challenge 1: two-pass BLOCK\_SIZE=1024 loop reads X\_dsv3 twice from HBM
</image>

<image source="notion-file-block://44295647-fb2a-8106-b53c-eddb0797e409/3c94d8aa-45eb-476b-b7dd-ea61ddc32db7?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d2_11_q1_mech_s3.svg">
Mechanism 1: register-resident single-pass forward saving only (x, w)
</image>

<image source="notion-file-block://44295647-fb2a-816d-a75b-c5174cd5fbee/9ccfb444-1704-4598-8e91-494166bc197e?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d2_12_q2_problem.svg">
Challenge 2: PyTorch backward explosion across \~10 launches
</image>

<image source="notion-file-block://44295647-fb2a-8167-9c1b-f388f233c787/4a5d5bf5-5f9c-4855-a2a7-2bc85682e75e?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d2_13_q2_mech_s3.svg">
Mechanism 2: fused per-row Triton backward emitting dx and prod for sum(0)
</image>

<image source="notion-file-block://44295647-fb2a-81b4-89a0-fb1bc588451c/e605905c-eff5-443f-9c9e-85f27ec6c2c8?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d2_14_q3_problem.svg">
Challenge 3: H=16384 register cliff, create\_graph=True, and warp-count traps
</image>

<image source="notion-file-block://44295647-fb2a-81a1-883f-e8d6d7fdc8ce/f48e307b-b7a9-428d-a34f-d8f1acba1b4a?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d2_15_q3_mech_s2.svg">
Mechanism 3: \_num\_warps\_for(BLOCK\_SIZE) table and safety fallback gates
</image>

<image source="notion-file-block://44295647-fb2a-8171-963e-f6b1e0205fb0/51c341d8-0662-4cae-b3a4-4b7d87ebdf0a?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d2_16_together.svg">
End-to-end routing across X\_short, X\_dsv3, and X\_wide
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
