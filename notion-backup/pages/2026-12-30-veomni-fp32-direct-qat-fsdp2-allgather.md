# FP32-direct quantization & FSDP2 low-precision all-gather without BF16 intermediate (VeOmni)

URL: https://app.notion.com/p/44695647fb2a81d29ac6ec1730c0f0c7?pvs=204

Here is the result of "fetch" for the Page with URL https://app.notion.com/p/44695647fb2a81d29ac6ec1730c0f0c7 as of 2026-12-30T18:38:12.179Z:
<page url="https://app.notion.com/p/44695647fb2a81d29ac6ec1730c0f0c7">
<ancestor-path>
<parent-data-source url="collection://ca8e198a-c473-4a1e-9548-62b56f47ff92" name="🏗️ Industrial Pretraining Architecture & Infra Tech Landscape (2026)"/>
<ancestor-2-database url="https://app.notion.com/p/76eec04f21284f68b8fa4d54ff512573" title=""/>
</ancestor-path>
<properties>
{"Category":"Low-Precision & Quantization","Core Mechanism":"Eliminates the FSDP2 BF16 intermediate cast in VeOmni across QAT (<code>quant_cuda</code>/<code>triton_quant</code>), DeepGEMM (<code>round_bf16=False</code>), TorchAO, and HF DeepSeek-V4/V4.1 export by quantizing FP32 master shards directly before all-gather into a unified 3-field <code>GatheredWeight(data_tensor, *, fmt, payload)</code> (<code>fp32|mxfp4|fp8|mxfp8</code>). Switches RTZ divisors (<code>6.0</code>/<code>448.0</code>) to Even/RTNE midpoint divisors <code>FP4_SHIFTED_SCALE_DIVISOR=7.0</code> and <code>FP8_SHIFTED_SCALE_DIVISOR=464.0</code> to keep Step-0 bit-identical without Step-1 E8M0 scale cliffs; adds C++ <code>_CPUOffloadAllGatherShard</code> (<code>weakref.ref</code> across <code>.to()</code>/<code>.pin_memory()</code>/<code>.narrow()</code>), dual-layout <code>_MXFP4ExpertAllGather</code> (packed nibbles on <code>Shard(0)</code>, Triton <code>fp4_unpack_nibbles</code> -> 1B E2M1 on <code>Shard(1)</code>), SM100 <code>block_size=(1, 32, 32)</code> tiled <code>transpose_fp8_weight</code> workaround for Triton 3.6 dual-store corruption on <code>row % 4 == 1</code>, and idempotent <code>reattach_low_precision_all_gather</code> for RL <code>model.cpu()</code> swaps.","Granularity":"Technique","Impact / Measured Results":"Analytical FSDP2 wire reduction vs BF16 (2.0 B/elem): <code>MXFP4 Shard(0)</code> sends 0.5 B/elem packed nibbles + 1/32 B E8M0 scale (4x payload reduction vs BF16, 8x vs FP32); <code>MXFP4 Shard(1)</code> (default EP+FSDP) sends 1.0 B/elem unpacked E2M1 + 1/32 B scale (2x vs BF16, 4x vs FP32). Verified on 2x NVIDIA GB200 (SM100, torch 2.11.0+cu130, deep-gemm 2.8.2): <code>test_deepgemm.py</code> 58 passed / 3 skipped (SM90-only), <code>test_deepgemm_distributed.py</code> 4 passed / 12 skipped (4/8-GPU), <code>test_zero_bf16_qat_all_gather.py</code> 7 passed; export parity checked on 2x H20 and full 40-layer <code>DeepSeek-V4.1-Flash-1017</code> vLLM regression passed on 16x H100 (TP8 DP2 EP16). NOT measured yet / disclosed: end-to-end training step-time / MFU throughput speedup, pretraining HBM peak delta, or long-run convergence loss curves.","Layer":"Training Infra","Maturity":"Open-source available","Parent Library / Framework":["https://app.notion.com/p/9b9145984b6a433abf69f32d2c06db67"],"Reference":"https://github.com/ByteDance-Seed/VeOmni/pull/1708","Source":["VeOmni"],"Technique":"FP32-direct quantization & FSDP2 low-precision all-gather without BF16 intermediate (VeOmni)","url":"https://app.notion.com/p/44695647fb2a81d29ac6ec1730c0f0c7"}
</properties>
<iconMetadata>null</iconMetadata>
<content>
## Core idea

Under standard PyTorch FSDP2 mixed precision (<code>param_dtype=torch.bfloat16</code>), sharded FP32 master weights are cast to BF16 before low-precision quantization kernels (<code>QAT</code>, <code>DeepGEMM</code>, <code>TorchAO</code>). BF16's 7-bit mantissa creates a rounding deadband that swallows small AdamW updates, transmits 2x–4x unnecessary bytes over the interconnect relative to 8-bit/4-bit payloads, and diverges from HuggingFace FP32 checkpoint export. Meanwhile, RTZ scale divisors (<code>6.0</code> for MXFP4, <code>448.0</code> for MXFP8) cause blocks sitting on Step-0 boundary <code>amax = 6.0 * 2^k</code> to double their UE8M0 scale factor on tiny Step-1 <code>+eps</code> increments, while naive <code>Shard(0)</code>-only packed nibble hooks break default EP+FSDP <code>Shard(1)</code> copy-out and drop Python <code>__dict__</code> hooks under <code>CPUOffloadPolicy</code>.

VeOmni PR #1708 eliminates the BF16 intermediate cast across quantization kernels, FSDP2 collectives, SM100 DeepGEMM, RL weight offload, and checkpoint export:

1. <b>FP32-direct quantizers & Even/RTNE anti-cliff divisors (</b><b><code>veomni/ops/qat/scale.py</code></b><b>, </b><b><code>fp4_blockwise.py</code></b><b>, </b><b><code>quant_cuda.py</code></b><b>, </b><b><code>triton_quant.py</code></b><b>, </b><b><code>veomni/ops/kernels/moe_experts/shared/deepgemm.py</code></b><b>, </b><b><code>veomni/ops/torchao.py</code></b><b>)</b>: TileLang CUDA and Triton ROCm QAT kernels read FP32 shards directly; DeepGEMM flips <code>round_bf16=False</code> default; TorchAO row-wise recipes expose a zero-cost FP32 all-gather pass-through. Scale calculation switches from RTZ <code>6.0</code>/<code>448.0</code> to Even/RTNE midpoint divisors <code>FP4_SHIFTED_SCALE_DIVISOR = 7.0</code> and <code>FP8_SHIFTED_SCALE_DIVISOR = 464.0</code> (midpoints between <code>{6.0, 4*2=8.0}</code> and <code>{448.0, 240*2=480.0}</code>), paired with an elevated FTZ floor so Step-0 stays 100% bit-identical while small Step-1 <code>+eps</code> updates avoid E8M0 scale flips. <code>_apply_ckpt_quant_defaults</code> auto-aligns training and DeepSeek-V4/V4.1 HF checkpoint export.
2. <b>Offload-safe C++ subclass, dual-layout MXFP4 & unified </b><b><code>GatheredWeight</code></b><b> (</b><b><code>veomni/distributed/fsdp2/low_precision_all_gather.py</code></b><b>, </b><b><code>low_precision_weight.py</code></b><b>)</b>: Replaces four legacy wrapper classes and local strong-ref cycles with a unified 3-field <code>GatheredWeight(data_tensor, *, fmt, payload=None)</code> (<code>fmt</code> in <code>"fp32" | "mxfp4" | "fp8" | "mxfp8"</code>, exposing <code>dtype=bfloat16</code> for uniform <code>foreach_reduce</code>, <code>torch.compile</code> flatten rules, and activation-offload exemptions). <code>_CPUOffloadAllGatherShard</code> uses C++ <code>_make_subclass</code> + <code>__torch_function__</code> + <code>weakref.ref(local)</code> to retain FSDP2 pre-all-gather hooks across <code>.to()</code>, <code>.pin_memory()</code>, and <code>.narrow()</code> without leaking GPU memory across RL <code>model.cpu()</code> cycles. <code>_MXFP4ExpertAllGather</code> ships packed 4-bit nibbles (<code>0.5 B/elem</code> + <code>scale_u8</code>) on <code>Shard(0)</code> and Triton-unpacked 1-byte E2M1 codes (<code>fp4_unpack_nibbles</code> -> native copy-out -> <code>fp4_dequant_weight</code>) on default <code>Shard(1)</code>.
3. <b>Blackwell SM100 </b><b><code>32x32</code></b><b> fix & idempotent RL hook re-attach (</b><b><code>deepgemm.py</code></b><b>, </b><b><code>low_precision_all_gather.py</code></b><b>)</b>: Works around a Triton 3.6 SM100 dual-store bug (emitting <code>Q</code> and <code>QT</code> simultaneously corrupts <code>row % 4 == 1</code> of <code>QT</code>) by quantizing <code>Q</code> once and transposing via tiled <code>transpose_fp8_weight</code>, enabling <code>block_size=(1, 32, 32)</code> on SM100 (fail-fast on SM90). Provides idempotent <code>reattach_low_precision_all_gather(model)</code> and <code>reset_sharded_param()</code> support after RL (<code>verl</code>) <code>model.cpu()</code>/<code>.to(device)</code> swaps, while skipping attach when <code>mixed_precision.enable=False</code> (inference / frozen DPO reference).

## Impact & evaluation boundaries

- <b>Analytical FSDP2 all-gather wire payload vs BF16 (</b><b><code>2.0 B/elem</code></b><b>)</b>:
  - <code>MXFP4 Shard(0)</code>: <code>0.5 B/elem</code> packed 4-bit nibbles + <code>1/32 B</code> E8M0 scale = <code>0.53125 B/elem</code> (<b>4x</b> data payload reduction vs BF16; <b>8x</b> vs raw FP32).
  - <code>MXFP4 Shard(1)</code> (default EP+FSDP): <code>1.0 B/elem</code> unpacked E2M1 bytes + <code>1/32 B</code> E8M0 scale = <code>1.03125 B/elem</code> (<b>2x</b> data payload reduction vs BF16; <b>4x</b> vs raw FP32).
- <b>Hardware & kernel verification (</b><b><code>ByteDance-Seed/VeOmni#1708</code></b><b>)</b>:
  - <b>2x NVIDIA GB200 (SM100, </b><b><code>torch 2.11.0+cu130</code></b><b>, </b><b><code>deep-gemm 2.8.2</code></b><b>, </b><b><code>transformers 5.27.0</code></b><b>)</b>: <code>test_deepgemm.py</code> <b>58 passed</b>, <code>3 skipped</code> (SM90-only); <code>test_deepgemm_distributed.py</code> <b>4 passed</b>, <code>12 skipped</code> (4/8-GPU cases); <code>test_zero_bf16_qat_all_gather.py</code> <b>7 passed</b> (CPU offload parity, <code>Shard(0)</code>/<code>Shard(1)</code>, RL <code>model.cpu()</code>/<code>.to(device)</code> reattach, <code>torch.compile</code>, bit-parity).
  - <b>2x H20 (SM90) & 16x H100 (</b><b><code>TP=8, DP=2, EP=16</code></b><b>)</b>: Validated quantized-weight export parity on H20 and full 40-layer <code>DeepSeek-V4.1-Flash-1017</code> vLLM regression on H100.
- <b>Evaluation boundaries (NOT disclosed / not measured yet)</b>: End-to-end training step-time / MFU throughput speedup, large-scale pretraining HBM peak deltas, and multi-thousand-step convergence loss curves comparing FP32-direct vs legacy BF16-intermediate are <b>not measured yet</b> in PR #1708.

## Public resources

- Primary PR: [ByteDance-Seed/VeOmni#1708 — Unify zero-BF16 FP32-direct quantization & FSDP2 low-precision all-gather](https://github.com/ByteDance-Seed/VeOmni/pull/1708) (commit <code>c421b17</code>, merged 2026-12-30)
- Documentation & tests: <code>docs/usage/low_precision_training.md</code>, <code>tests/ops/qat/test_zero_bf16_qat_all_gather.py</code>
- Implementation: <code>veomni/distributed/fsdp2/{low_precision_all_gather.py,low_precision_weight.py}</code>, <code>veomni/ops/qat/{scale.py,fp4_blockwise.py,fp8_blockwise.py,quant_cuda.py,triton_quant.py}</code>, <code>veomni/ops/kernels/moe_experts/shared/deepgemm.py</code>, <code>veomni/ops/torchao.py</code>, <code>veomni/models/configuration_base.py</code>, <code>veomni/models/{seed_omni/modules/deepseek_v41,transformers/deepseek_v4}/</code>

## Relationship to existing entries

- Belongs to <mention url="https://app.notion.com/p/9b9145984b6a433abf69f32d2c06db67">VeOmni (model-centric omni-modal training framework)</mention> and supersedes/unifies the legacy per-op BF16-intermediate FSDP2 wrapper documented in <mention url="https://app.notion.com/p/40c95647fb2a81b78088da520789773f">FP8 expert-weight all-gather in VeOmni FSDP2 (quantize-before-gather DeepGEMM payload + block scales)</mention> across <code>QAT</code>, <code>DeepGEMM</code>, and <code>TorchAO</code> via a single <code>GatheredWeight</code> abstraction.
- Extends <mention url="https://app.notion.com/p/40895647fb2a817bb0e6e413e206db9f">VeOmni deepgemm_fp8 (orientation-matched blockwise-FP8 MoE expert training on DeepGEMM)</mention> to Blackwell SM100 <code>block_size=(1, 32, 32)</code> with the tiled <code>transpose_fp8_weight</code> dual-store workaround.
- Complements FP4 weight & indexer math in <mention url="https://app.notion.com/p/ad31c31051744ea2b53ea97c1417ac71">FP4 QAT (MXFP4 expert weights + indexer QK path)</mention> and the multi-accelerator stack in <mention url="https://app.notion.com/p/44495647fb2a81f2abd2d07adb2bbac7">Ascend 950 Stage-1 training stack & persistent 2D-UB Triton kv_round for DeepSeek-V4.1 (VeOmni)</mention>.

## Research follow-ups

- [ ] Benchmark end-to-end training step time, FSDP2 all-gather latency, and MFU speedup on multi-node Blackwell GB200 (<code>EP+FSDP Shard(1)</code> + <code>CPUOffloadPolicy</code>).
- [ ] Track long-horizon pretraining convergence (loss / grad-norm) under <code>7.0</code>/<code>464.0</code> Even/RTNE divisors vs <code>6.0</code>/<code>448.0</code> cliffs without BF16 deadband.
- [ ] Verify whether future Triton (<code>> 3.6</code>) resolves SM100 <code>block_size=32</code> dual-store corruption so tiled <code>transpose_fp8_weight</code> can re-fuse into a single pass.

## Papers & slides

- GitHub deck folder: [2026-12-30-veomni-fp32-direct-qat-fsdp2-allgather](https://github.com/wang-zerui/pretraining-landscape-decks/tree/main/decks/infra/2026-12-30-veomni-fp32-direct-qat-fsdp2-allgather)
- Companion deck (<code>.pptx</code> and <code>.pdf</code>):

<file source="notion-file-block://44695647-fb2a-815a-b373-cb6a7d819c04/23e8e8f0-2144-43ad-aad8-d08d01279981?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=2026-12-30-veomni-fp32-direct-qat-fsdp2-allgather.pptx" />

<pdf source="notion-file-block://44695647-fb2a-81c8-af35-f5625995f949/9248955d-0af8-4fa1-86be-873e439ca70b?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=2026-12-30-veomni-fp32-direct-qat-fsdp2-allgather.pdf" />

### Slide architecture & mechanism figures

<image source="notion-file-block://44695647-fb2a-8179-b35e-f0223f5b33aa/fd748ca6-6919-49b4-bdbc-8bbad3843cd1?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d2_01_hook_fsdp2_quant.svg">
Legacy FSDP2 + QAT Double-Rounding Path
</image>

<image source="notion-file-block://44695647-fb2a-818f-9c69-f13372994003/3b2f7757-f994-4912-ba40-e45bfefa95e1?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d2_02_bg_toy.svg">
Running Example: 2-Rank FSDP2 + EP with FP32 Master W \[128, 256\]
</image>

<image source="notion-file-block://44695647-fb2a-8144-a28f-d25ca2b0f983/8a40cfee-0ab7-4137-89aa-d307fbd71cbe?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d2_03_suitor_fp32_ag.svg">
Suitor 1: Uncompressed FP32 All-Gather
</image>

<image source="notion-file-block://44695647-fb2a-810f-9808-d9b18703362b/b146187c-b076-455b-a9ad-467f417021d1?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d2_04_suitor_shard0.svg">
Suitor 2: Shard(0)-Only Packed 4-Bit Hook
</image>

<image source="notion-file-block://44695647-fb2a-816b-bb8c-f962c6e913d4/41ed43f5-d340-44b8-868e-97beb416a2eb?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d2_05_villain.svg">
Structural Culprit: BF16 Rounding + Scale Cliffs + Fragmented Hooks
</image>

<image source="notion-file-block://44695647-fb2a-81d2-8fda-d3895e09af88/af2b99db-9001-48fd-8a1d-38cf21271c69?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d2_06_dark_dilemma.svg">
The Design Dilemma: BF16 Deadband vs Uncompressed/Fragile Hooks
</image>

<image source="notion-file-block://44695647-fb2a-8108-9be0-e928215778b3/ad9861b4-686d-4c7c-9f21-5620ad8c9aa7?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d2_07_insight.svg">
Insight: FP32-Direct Quantize Into Unified GatheredWeight
</image>

<image source="notion-file-block://44695647-fb2a-8147-b806-da48175fab32/8ece6682-bdbe-42c2-8799-9158fbf9323c?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d2_08_overview.svg">
VeOmni Zero-BF16 FP32-Direct Quantization Architecture
</image>

<image source="notion-file-block://44695647-fb2a-81ff-9cfe-f48f799f5ff5/0e3b7e14-79d7-4a8c-9901-86492455082e?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d2_09_q1_problem.svg">
Problem 1: BF16 Deadband & RTZ Scale Cliffs Corrupt Step-1
</image>

<image source="notion-file-block://44695647-fb2a-81e5-ad6e-c073bd41e3ae/02fad638-f069-4e38-9266-0a61661788f9?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d2_10_q1_mech.svg">
Q1 Mechanism: Direct FP32 Kernels & Even/RTNE Divisors
</image>

<image source="notion-file-block://44695647-fb2a-810b-81f7-e87028d3faaf/05f64a66-754b-4131-987b-611e951e63b5?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d2_11_q2_problem.svg">
Problem 2: Shard(1) Copy-Out, CPUOffload & Memory Leaks
</image>

<image source="notion-file-block://44695647-fb2a-81fa-8245-ccf302b61a01/a989aab5-8408-4746-9ef1-48512eab9da1?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d2_12_q2_mech.svg">
Q2 Mechanism: Offload Subclass, Dual-Layout MXFP4 & GatheredWeight
</image>

<image source="notion-file-block://44695647-fb2a-818d-bb48-d2aa17985677/fa7fbc6c-e0c2-45b2-9680-e57a279b2315?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d2_12b_q3_problem.svg">
Problem 3: SM100 32x32 Dual-Store Corruption & RL Hook Loss
</image>

<image source="notion-file-block://44695647-fb2a-8168-82a7-c5e125864c01/e563c752-fee1-4853-8700-5ce025d802b3?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d2_13_q3_mech.svg">
Q3 Mechanism: SM100 DeepGEMM 32x32 Fix & RL Hook Re-Attach
</image>

<image source="notion-file-block://44695647-fb2a-8114-befb-e37c4f8b456d/d18394bf-594d-4e8a-8252-29cffcd0cd68?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d2_14_together.svg">
End-to-End Zero-BF16 Step: Shard -> Quantize -> AG -> GEMM -> Reduce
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
