# Multi-read RMSNorm & autograd passthrough gradient fan-in (MCore moe_fuse_input_grad + TE return_input)

URL: https://app.notion.com/p/44495647fb2a81dfbd9ce0bdbe18ef37?pvs=204

Here is the result of "fetch" for the Page with URL https://app.notion.com/p/44495647fb2a81dfbd9ce0bdbe18ef37 as of 2026-12-28T18:31:10.682Z:
<page url="https://app.notion.com/p/44495647fb2a81dfbd9ce0bdbe18ef37">
<ancestor-path>
<parent-data-source url="collection://ca8e198a-c473-4a1e-9548-62b56f47ff92" name="🏗️ Industrial Pretraining Architecture & Infra Tech Landscape (2026)"/>
<ancestor-2-database url="https://app.notion.com/p/76eec04f21284f68b8fa4d54ff512573" title=""/>
</ancestor-path>
<properties>
{"Category":"Kernel Fusion & Runtime","Core Mechanism":"Co-designs consumer-aware backward gradient fan-in across Megatron-Core (#9522, commit 19ebef4) and TransformerEngine (#4067, commit 098cbb2) while preserving PyTorch autograd tracking. MCore's [TransformerConfig.moe](http://TransformerConfig.moe)\\_fuse\\_input\\_grad enables \\_MultiReadRMSNorm (multi\\_read\\_rmsnorm, max 3 reads, hidden \\<= 65536), returning storage-aliased y.view() outputs (3 for dispatch/router/shared, or 2 with moe\\_shared\\_expert\\_overlap/no shared expert) plus optional x.view() residual and running one persistent Triton backward kernel (\\_rmsnorm\\_bwd\\_multi\\_read\\_kernel, grid=min(rows, 2\\*SMs)) that sums grads in FP32, folds residual into dx, and deterministically reduces dw\\_partial.sum(dim=0), guarded by \\_validate\\_moe\\_fuse\\_input\\_grad. TE adds return\\_input: bool = False on te.Linear and te.LayerNormLinear so autograd delivers grad\\_returned\\_input directly into gemm.cpp (C=grad\\_returned\\_input, accumulate=True) or tex.rmsnorm\\_bwd\\_add (cuDNN >= 9.21.0 or TE kernel), with clean fallbacks for col-TP, Userbuffers, quantized dgrad, custom recipes, and torch.compile.","Granularity":"Technique","Impact / Measured Results":"Not measured yet: neither MCore #9522 nor TE #4067 publishes wall-clock kernel latency, HBM bandwidth, or end-to-end training step speedup. Analytically eliminates up to 2 extra \\[tokens, hidden\\] backward add kernels per MoE layer (1 with moe\\_shared\\_expert\\_overlap or no shared expert) plus the fused\\_residual\\_rmsnorm add, and 1 \\[tokens, hidden\\] add per return\\_input=True edge on TE Linear / LayerNormLinear; MCore holds up to 2 extra \\[tokens, hidden\\] grad buffers live until norm backward and uses single-rounded FP32 summation (ULP diff vs sequential adds). Both PRs include passing unit and numerical determinism tests (test\\_fused\\_multi\\_read\\_[rmsnorm.py](http://rmsnorm.py), test\\_moe\\_fuse\\_input\\_[grad.py](http://grad.py), TE test\\_[numerics.py](http://numerics.py), test\\_[sanity.py](http://sanity.py), run\\_[numerics.py](http://numerics.py)).","Layer":"Training Infra","Maturity":"Open-source available","Reference":"https://github.com/NVIDIA/Megatron-LM/pull/9522","Source":["Megatron-LM / MCore","TransformerEngine"],"Technique":"Multi-read RMSNorm & autograd passthrough gradient fan-in (MCore moe\\_fuse\\_input\\_grad + TE return\\_input)","url":"https://app.notion.com/p/44495647fb2a81dfbd9ce0bdbe18ef37"}
</properties>
<iconMetadata>null</iconMetadata>
<content>
## Core idea

NVIDIA Megatron-LM PR [#9522](https://github.com/NVIDIA/Megatron-LM/pull/9522) (merged 2026-12-22, commit <code>19ebef4</code> across <code>fused_multi_read_rmsnorm.py</code>, <code>transformer_config.py</code>, <code>transformer_layer.py</code>, and <code>moe_layer.py</code>) and TransformerEngine PR [#4067](https://github.com/NVIDIA/TransformerEngine/pull/4067) (merged 2026-12-16, commit <code>098cbb2</code> across <code>layernorm_linear.py</code>, <code>linear.py</code>, <code>rmsnorm_api.cpp</code>, and <code>gemm.cpp</code>) co-design consumer-aware backward gradient fan-in without breaking PyTorch autograd dependency tracking or out-of-band buffer aliasing.

Note on PR scope: although Megatron-LM #9522's title mentions attention residual gradients, the merged code implements the MoE pre-MLP side (<code>moe_fuse_input_grad</code>), while TE #4067 provides the <code>return_input</code> passthrough building block for linear/norm layers (superseding #3898's out-of-band <code>_grad_fanin</code> buffer design).

1. <b>Multi-read RMSNorm backward fusion (MCore #9522, </b><b><code>moe_fuse_input_grad</code></b><b>)</b>: When <code>TransformerConfig.moe_fuse_input_grad=True</code>, <code>_MultiReadRMSNorm</code> (<code>multi_read_rmsnorm</code>, max 3 reads, <code>hidden &lt;= 65536</code>) computes RMSNorm once and returns <code>num_reads</code> storage-aliased <code>y.view()</code> tensors (3 reads for dispatch, <code>router_input</code>, and <code>shared_expert_input</code>; 2 reads when <code>moe_shared_expert_overlap</code> is enabled or no shared expert exists) plus an optional <code>x.view()</code> residual. Backward executes one persistent Triton kernel <code>_rmsnorm_bwd_multi_read_kernel</code> (<code>grid = min(num_rows, 2 * SMs)</code>, <code>BLOCK_H = next_power_of_2(hidden)</code>, <code>_num_warps</code> in 4/8/16) summing <code>g0 + g1 [+ g2]</code> in FP32 registers, folding optional <code>res_ptr</code> (<code>HAS_RES</code>) directly into <code>dx</code>, and reducing <code>dw_partial.sum(dim=0)</code> deterministically.
2. <b>Autograd passthrough gradient fan-in (TE #4067, </b><b><code>return_input=True</code></b><b>)</b>: Both <code>te.Linear</code> and <code>te.LayerNormLinear</code> accept <code>return_input: bool = False</code> and return <code>inp</code> as the final forward output so PyTorch autograd tracks view dependencies and passes <code>grad_returned_input</code> into backward. <code>te.Linear</code> sets <code>C = grad_returned_input</code> with <code>accumulate=True</code> inside <code>gemm.cpp</code> (<code>D = alpha * op(A)op(B) + beta * C</code>), and <code>te.LayerNormLinear</code> calls <code>tex.rmsnorm_bwd_add(dgrad, inputmat, grad_returned_input.reshape(inputmat.shape), rsigma, ln_weight, ...)</code> when dtypes match <code>ln_weight</code>.
3. <b>Explicit guards, memory lifetime, and fallback safety</b>: MCore <code>_validate_moe_fuse_input_grad</code> rejects incompatible configurations (<code>full</code> recompute, <code>layernorm</code>/<code>moe</code> selective recompute, <code>mlp_norm</code> offload, <code>fp32_residual_connection</code>, <code>moe_megakernel_backend</code>, <code>overlap_moe_expert_parallel_comm</code>, <code>enable_mhc_connections</code>, <code>wide_residual</code>, <code>moe_shortcut_connection</code>, <code>mlp_chunks_for_training &gt; 1</code>, <code>moe_training_matches_inference</code>, and non-RMSNorm); up to 2 extra <code>[tokens, hidden]</code> grad slots remain live until norm backward, and single-rounded FP32 summation differs in the ULP from sequential adds. TE cleanly falls back to post-GEMM external adds (for column-TP, Userbuffers overlap, quantized dgrad, or custom recipes), uses TE's norm kernel when cuDNN \< 9.21.0 lacks safe zero-centered gamma wtype support, and keeps <code>return_input + requires_grad</code> on eager under <code>torch.compile</code>.

## Impact & evaluation boundaries

<b>Measurement status</b>: <b>Not measured yet</b> — neither Megatron-LM #9522 nor TransformerEngine #4067 publishes wall-clock kernel latency, HBM bandwidth reduction, or end-to-end training step speedup.

<b>Analytical gradient-fan-in elimination & verified correctness checks</b>:

- <b>MCore MoE pre-MLP block</b>: Analytically eliminates up to <code>2</code> standalone <code>[tokens, hidden]</code> backward elementwise add kernels per MoE layer (<code>1</code> when <code>moe_shared_expert_overlap</code> is active or no shared expert exists) plus the <code>fused_residual_rmsnorm</code> add, at a peak memory cost of up to <code>2</code> extra live <code>[tokens, hidden]</code> gradient buffers held until norm backward runs.
- <b>TE Linear / LayerNormLinear edge</b>: Analytically eliminates <code>1</code> standalone <code>[tokens, hidden]</code> backward add kernel per <code>return_input=True</code> multi-consumer edge when GEMM <code>C</code>-accumulation or <code>tex.rmsnorm_bwd_add</code> fast paths are eligible.
- <b>Unit & determinism test coverage</b>: Both PRs include unit and numerical determinism checks that pass (MCore <code>test_fused_multi_read_rmsnorm.py</code>, <code>test_moe_fuse_input_grad.py</code>, deterministic norm manifest; TE <code>test_numerics.py</code>, <code>test_sanity.py</code>, <code>run_numerics.py</code>).

<b>Not disclosed / evaluation boundaries</b>:

- Wall-clock microbenchmark latency (us) or HBM bandwidth comparison for <code>_rmsnorm_bwd_multi_read_kernel</code>, <code>gemm.cpp</code> <code>accumulate=True</code>, or <code>tex.rmsnorm_bwd_add</code> vs PyTorch eager adds.
- End-to-end step-time speedup and peak HBM delta on multi-node MoE pretraining clusters.
- Attention-side residual wiring inside Megatron-LM (not yet wired in #9522 despite the PR title).

## Public resources

- MCore PR: [NVIDIA/Megatron-LM#9522](https://github.com/NVIDIA/Megatron-LM/pull/9522) (merged 2026-12-22, commit <code>19ebef4</code>)
- TE PR: [NVIDIA/TransformerEngine#4067](https://github.com/NVIDIA/TransformerEngine/pull/4067) (merged 2026-12-16, commit <code>098cbb2</code>)
- Key files: <code>megatron/core/fusions/fused_multi_read_rmsnorm.py</code>, <code>megatron/core/transformer/transformer_config.py</code>, <code>megatron/core/transformer/transformer_layer.py</code>, <code>megatron/core/transformer/moe/moe_layer.py</code>, <code>tests/unit_tests/fusions/test_fused_multi_read_rmsnorm.py</code>, <code>tests/unit_tests/transformer/moe/test_moe_fuse_input_grad.py</code>, <code>transformer_engine/pytorch/module/layernorm_linear.py</code>, <code>transformer_engine/pytorch/module/linear.py</code>, <code>transformer_engine/common/normalization/rmsnorm/rmsnorm_api.cpp</code>, <code>transformer_engine/pytorch/csrc/extensions/gemm.cpp</code>

## Relationship to existing entries

- Extends backward gradient-fusion and alias-safety ideas alongside <mention url="https://app.notion.com/p/44395647fb2a81e294e5f68c4e827497">Direct grad_buffer() write for distributed-weight grouped wgrads (TE GroupedLinear / GroupedMLP)</mention> (which routes grouped wgrads directly into FSDP buckets) and <mention url="https://app.notion.com/p/40b95647fb2a81ce87e8d125ad850c57">Spill-free backward tiles for streamwise wide-residual kernels (16×512 backward-only Triton tile)</mention> (which keeps multi-branch residual backward inside Triton without extra spills).
- Preserves deterministic <code>dw</code> reductions via fixed CTA tiling and <code>dw_partial.sum(dim=0)</code>, matching determinism constraints studied in <mention url="https://app.notion.com/p/44295647fb2a81399585ffe0ac1bb5fa">Single-pass forward & fused backward for batch-invariant RMSNorm (VeOmni)</mention>.

## Research follow-ups

- [ ] Profile <code>moe_fuse_input_grad=True</code> and <code>te.LayerNormLinear(return_input=True)</code> with <code>nsys</code> on H100/B200 MoE layers to quantify backward kernel-launch and HBM traffic savings vs peak live activation/grad memory (+up to 2 <code>[T, H]</code> buffers).
- [ ] Track follow-up MCore PRs that wire TE #4067's <code>return_input=True</code> into attention residual branches (completing the scope hinted in #9522's title).
- [ ] Evaluate extending <code>return_input=True</code> passthrough epilogue accumulation to quantized <code>dgrad</code> and Userbuffers-overlapped GEMM paths.

## Papers & slides

Companion USENIX-style talk deck (21 logical slides / 25 PDF pages, 16 custom SVG architecture/workflow diagrams, with Chinese speaker notes):

- <b>Story arc (Plot P2)</b>: Exposes how PyTorch autograd's consumer-blind fan-out forces up to 2 redundant <code>[T, H]</code> gradient-add kernels before MoE RMSNorm backward and 1 extra add per residual edge on TE projections, while naive out-of-band buffer mutation (#3898) breaks autograd safety. Returning view/passthrough outputs lets autograd own dependency edges while folding gradient sums directly into a single persistent Triton RMSNorm backward kernel (#9522), GEMM <code>C</code>-accumulation epilogues, or <code>tex.rmsnorm_bwd_add</code> (#4067). Wall-clock speedups are explicitly marked as not measured yet.
- <b>GitHub Deck Folder</b>: [2026-12-28-mcore-te-multi-read-grad-fanin (branch survey/2026-12-28)](https://github.com/wang-zerui/pretraining-landscape-decks/tree/survey/2026-12-28/decks/infra/2026-12-28-mcore-te-multi-read-grad-fanin)

<file source="notion-file-block://44495647-fb2a-81fc-b119-ffc7f03fc804/8b65f9d7-db69-45f2-8eaf-eb5ebb8baa3b?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=2026-12-28-mcore-te-multi-read-grad-fanin.pptx" />

<pdf source="notion-file-block://44495647-fb2a-8142-b662-dd0bb5902035/51f5c50a-8be5-415b-8d1d-8a1e901b4e76?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=2026-12-28-mcore-te-multi-read-grad-fanin.pdf" />

<image source="notion-file-block://44495647-fb2a-8124-b45c-c1a29d7603d8/c1a9d505-3c18-4798-a209-41429a3ebd6d?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d2_01_hook.svg">
Multi-consumer fan-out in MoE and TE residual blocks triggers redundant backward \[T, H\] adds
</image>

<image source="notion-file-block://44495647-fb2a-814e-9b62-e5b8e02d16ac/cfdf0b79-e4a7-4000-bef2-3c845bd1b970?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d2_02_bg_toy.svg">
Running example: pre-MLP MoE 3-way fan-out and TE Linear / LayerNormLinear residual branch
</image>

<image source="notion-file-block://44495647-fb2a-8171-a619-cbd5bec4f5a9/8c58e5e1-3ec9-47fa-904b-057659422ef6?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d2_03_suitor_autograd.svg">
Suitor 1 rejected: default PyTorch autograd emits sequential \[T, H\] HBM add kernels before norm backward
</image>

<image source="notion-file-block://44495647-fb2a-81ea-bb2a-fd2752df81b0/2ec33391-a7b9-4f50-98b3-f919a3021edc?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d2_04_suitor_oob.svg">
Suitor 2 rejected: early #3898 out-of-band buffer mutation bypasses PyTorch autograd safety
</image>

<image source="notion-file-block://44495647-fb2a-81ff-9afe-cb39136c6fb3/a29cf2b6-ac28-4b9c-b1d6-97fb82afa296?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d2_05_villain.svg">
Structural villain: consumer-blind autograd fan-out wastes HBM traffic before kernels that already read \[T, H\]
</image>

<image source="notion-file-block://44495647-fb2a-81a5-bfdd-c377ba1b6f88/9b6e4d65-37ad-4e30-a8df-8389543fbdfa?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d2_06_dark.svg">
Design tension between standard autograd graph safety and zero-extra-add backward fan-in
</image>

<image source="notion-file-block://44495647-fb2a-81fe-9750-e82d9fdc9648/9f24b325-9902-4de9-a1ba-803b60eb71f6?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d2_07_insight.svg">
Core insight: return storage-aliased views / passthrough input in forward so kernels fuse fan-in in backward
</image>

<image source="notion-file-block://44495647-fb2a-8187-ad57-dd5b235bcbe8/d06391d5-d2a8-45bd-94ca-c0b2986dcce7?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d2_08_overview.svg">
Co-designed architecture across MCore #9522 (\_MultiReadRMSNorm) and TE #4067 (return\_input=True)
</image>

<image source="notion-file-block://44495647-fb2a-81e3-8d10-ceaeb6246f08/a085b7e3-e379-4795-bd35-ee40b958e75c?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d2_09_q1_problem.svg">
Quest 1 problem: pre-MLP RMSNorm fan-out across Dispatch, Router, Shared FC1, and residual skip
</image>

<image source="notion-file-block://44495647-fb2a-8176-ab31-ca9eed43d494/87f0154b-0706-4e88-b4ee-fef58a8c0612?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d2_10_q1_mech_s3.svg">
Mechanism 1: \_MultiReadRMSNorm view aliasing + persistent \_rmsnorm\_bwd\_multi\_read\_kernel
</image>

<image source="notion-file-block://44495647-fb2a-8100-931d-ffdd32177812/96bf3b30-32cb-414e-91b6-9c490f2a2eb9?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d2_11_q2_problem.svg">
Quest 2 problem: residual gradient fan-in into te.Linear and te.LayerNormLinear
</image>

<image source="notion-file-block://44495647-fb2a-816f-9bea-c022c308e2e9/170ad83a-fa21-4a51-b453-4391c356b77d?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d2_12_q2_mech_s2.svg">
Mechanism 2: TE return\_input=True passthrough wired into gemm.cpp C accumulation and tex.rmsnorm\_bwd\_add
</image>

<image source="notion-file-block://44495647-fb2a-81f5-8d3f-f00bcfbd9483/938e7d99-b2ba-4906-962c-75396c0ecc14?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d2_12b_q3_problem.svg">
Quest 3 problem: recompute/overlap incompatibilities, cuDNN \< 9.21 zero-gamma quirks, and grad slot lifetime
</image>

<image source="notion-file-block://44495647-fb2a-81de-9d7a-d87a25ba4603/9ba90ee3-cc56-48aa-9eb6-64302daa8759?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d2_13_q3_mech_s2.svg">
Mechanism 3: explicit MCore config validator, TE clean fallbacks, memory trade-off, and FP32 single-round numerics
</image>

<image source="notion-file-block://44495647-fb2a-81dd-895b-e93f37f47a7f/2109f537-4f17-48da-b36a-112f989d74bf?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d2_14_together.svg">
Putting it together: zero external fan-in add kernels across TE attention and MCore MoE backward
</image>

<image source="notion-file-block://44495647-fb2a-81f8-8faf-c3320c6ed7f1/28b1b9d3-d163-488f-acbf-3f3339fab9a9?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d2_15_matrix.svg">
Analytical backward savings matrix and explicit not-measured-yet status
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
