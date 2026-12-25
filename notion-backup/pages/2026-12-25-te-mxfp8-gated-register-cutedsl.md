# Register-resident CuTeDSL kernel for gated MXFP8 activations (MXFP8GatedQuantizeG2RKernel)

URL: https://app.notion.com/p/44195647fb2a81e3987dfea52e4ec866?pvs=204

Here is the result of "fetch" for the Page with URL https://app.notion.com/p/44195647fb2a81e3987dfea52e4ec866 as of 2026-12-25T18:37:09.171Z:
<page url="https://app.notion.com/p/44195647fb2a81e3987dfea52e4ec866">
<ancestor-path>
<parent-data-source url="collection://ca8e198a-c473-4a1e-9548-62b56f47ff92" name="🏗️ Industrial Pretraining Architecture & Infra Tech Landscape (2026)"/>
<ancestor-2-database url="https://app.notion.com/p/76eec04f21284f68b8fa4d54ff512573" title=""/>
</ancestor-path>
<properties>
{"Category":"Low-Precision & Quantization","Core Mechanism":"MXFP8GatedQuantizeG2RKernel (quantize\\_mxfp8\\_gated\\_g2r\\_[bidim.py](http://bidim.py)) replaces shared-memory staging in CuTeDSL fused gated MXFP8 quantization (SwiGLU, GeGLU, ReGLU, QGeGLU, SReGLU, GLU, clamped\\_swiglu, situglu forward and backward) with register-resident 32x256 single-band CTAs (8x32 threads, 4x8 elements/thread, 64 regs/thread, \\_MIN\\_BLOCKS\\_PER\\_MP=4) sharing quantize\\_mxfp8\\_rmem\\_tile\\_bidimensional and sequential rX0/rX1 R2G stores. In SwiGLU forward, row\\_takes\\_fast\\_rcp checks min\\_nan\\_bf16x2 >= -80 per 8-column thread row to safely emit single-trip rcp\\_f32\\_in\\_range without per-element IEEE range guards, while MXFP8GatedQuantizeEntry.preferred\\_kernels dispatches G2R when BF16, COLWISE, S\\_col%8==0, (M+31)//32\\<=65535, and (if swizzled backward) N%128==0, falling back cleanly to G2SKernel on tail shapes.","Granularity":"Technique","Impact / Measured Results":"On GB200 vs main@7e06fef2 (BF16 in, E4M3 row+col+swizzled scales, median of 500 L2-flushed calls): dSwiGLU 16384x18432 speeds up 2.17x (925.15 -> 426.00 us; compact 2.12x 903.17 -> 427.02 us), dSwiGLU 4096x18432 speeds up 2.04x (239.62 -> 117.70 us; compact 1.97x 234.22 -> 119.12 us), SwiGLU 16384x36864 speeds up 1.68x (495.98 -> 295.18 us; 4K 1.60x 133.39 -> 83.58 us; colwise-only 4K 1.35x 92.16 -> 68.32 us), GeGLU 4K achieves 1.09x (111.02 -> 101.42 us), and tail compact dSwiGLU 993x7200 reaches 1.56x (35.22 -> 22.56 us), with 10,470 passing parity/unit tests and clean racecheck/synccheck. Not disclosed: isolated ablation between SMEM removal and fast\\_rcp on SwiGLU fwd, end-to-end training step time/MFU impact, or grouped-MoE gated support.","Layer":"Training Infra","Maturity":"Open-source available","Reference":"https://github.com/NVIDIA/TransformerEngine/pull/3853","Source":["TransformerEngine"],"Technique":"Register-resident CuTeDSL kernel for gated MXFP8 activations (MXFP8GatedQuantizeG2RKernel)","url":"https://app.notion.com/p/44195647fb2a81e3987dfea52e4ec866"}
</properties>
<iconMetadata>null</iconMetadata>
<content>
## Core idea

NVIDIA TransformerEngine PR #3853 introduces <code>MXFP8GatedQuantizeG2RKernel</code> (<code>quantize_mxfp8_gated_g2r_bidim.py</code>), a register-resident CuTeDSL kernel that fuses gated MLP activations (<code>SwiGLU</code>, <code>GeGLU</code>, <code>ReGLU</code>, <code>QGeGLU</code>, <code>SReGLU</code>, <code>GLU</code>, <code>clamped_swiglu</code>, <code>situglu</code>, forward and backward) directly with dual-axis MXFP8 (<code>1x32</code> rowwise and <code>32x1</code> columnwise E4M3 + E8M0 scale) quantization without shared-memory staging. Rather than TMA-loading into SMEM, writing the gated output back to SMEM, and issuing proxy fences/barriers (<code>MXFP8GatedQuantizeG2SKernel</code>), each <code>8x32</code> CTA processes a single <code>32x256</code> band (4 rows x 8 columns per thread, <code>_MIN_BLOCKS_PER_MP=4</code>, 64 registers/thread) and reuses the refactored <code>quantize_mxfp8_rmem_tile_bidimensional</code> register quantizer sequentially over backward <code>[d_act | d_gate]</code> halves.

Three design choices preserve full numerical and layout parity with the C++/G2S baseline:

1. <b>Per-row guarded fast sigmoid reciprocal (</b><b><code>row_takes_fast_rcp</code></b><b>)</b>: In <code>SwiGLU</code> forward, IEEE <code>1 / (1 + exp(-x))</code> emits per-element range-check guards (<code>ptxas</code>) accounting for roughly one third of forward instructions; <code>row_takes_fast_rcp</code> folds the 8 BF16 values per thread row via <code>min_nan_bf16x2 >= SIGMOID_FAST_RCP_MIN</code> (<code>-80</code>) so valid rows take single-trip <code>rcp_f32_in_range</code> (<code>FAST_RCP=True</code>, <code>1 <= 1+exp(-x) < 2^126</code>) while out-of-range/NaN rows fall back to exact IEEE division.
2. <b>Exact backward swizzled-scale dispatch</b>: Because backward concatenates <code>[d_act | d_gate]</code> across width <code>2N</code> while Blackwell swizzled scales tile columns in <code>128</code>-column atoms, <code>eligible_to_dispatch</code> requires <code>(mGatedInput.shape[1] // 2) % 128 == 0</code> (<code>N % 128 == 0</code>) when <code>IS_BWD and WITH_GEMM_SWIZZLED_SCALES</code>, allowing <code>derive_swizzled_scale_layout</code> to compute <code>d_gate</code> scale pointers via pure pointer offsets and cleanly falling back via <code>MXFP8GatedQuantizeEntry.preferred_kernels</code> to <code>MXFP8GatedQuantizeG2SKernel</code> on tail shapes such as <code>[993, 7200]</code>.
3. <b>NaN block-scale parity</b>: All-NaN <code>1x32</code>/<code>32x1</code> blocks write <code>0xFF</code> E8M0 scale (whereas CUDA gated writes <code>0</code>; both dequantize to NaN).

## Impact & evaluation boundaries

<b>GB200 latency vs </b><b><code>main@7e06fef2</code></b> (BF16 input, E4M3 output, both directions + swizzled scales unless noted; median of 500 calls, L2 flushed; CUPTI kernel timings agree):

- <code>SwiGLU</code> <code>4096x36864</code> (fwd): <code>133.39 us -> 83.58 us</code> (<code>1.60x</code>)
- <code>SwiGLU</code> <code>16384x36864</code> (fwd): <code>495.98 us -> 295.18 us</code> (<code>1.68x</code>)
- <code>dSwiGLU</code> <code>4096x18432</code> (bwd): <code>239.62 us -> 117.70 us</code> (<code>2.04x</code>)
- <code>dSwiGLU</code> <code>16384x18432</code> (bwd): <code>925.15 us -> 426.00 us</code> (<code>2.17x</code>)
- <code>dSwiGLU, compact scales</code> <code>4096x18432</code>: <code>234.22 us -> 119.12 us</code> (<code>1.97x</code>)
- <code>dSwiGLU, compact scales</code> <code>16384x18432</code>: <code>903.17 us -> 427.02 us</code> (<code>2.12x</code>)
- <code>SwiGLU, columnwise only</code> <code>4096x36864</code>: <code>92.16 us -> 68.32 us</code> (<code>1.35x</code>)
- <code>GeGLU</code> <code>4096x36864</code>: <code>111.02 us -> 101.42 us</code> (<code>1.09x</code>)
- <code>dSwiGLU, compact scales</code> <code>993x7200</code>: <code>35.22 us -> 22.56 us</code> (<code>1.56x</code>)
- <code>SwiGLU</code> <code>993x14400</code>: <code>25.60 us -> 19.28 us</code> (<code>1.33x</code>)
- Non-gated <code>GeLU</code> and fallback paths (<code>FP16</code>/<code>FP32</code>, rowwise-only, unaligned <code>mS_col</code>, swizzled backward with <code>N % 128 != 0</code>): <code>1.00x</code>.

<b>Correctness & sanitizer validation on GB200</b>:

- <code>test_mxfp8_cutedsl_backend.py</code>: 3,340 tests passed; C++ fused cast+gated parity suite: 2,307 passed; <code>*CastMXFP8ActExact*</code>: 3,528 passed; <code>*GroupedFusedCastMXFP8*</code>: 1,295 passed.
- <code>compute-sanitizer --tool racecheck</code> and <code>synccheck</code> reported clean; swizzled BF16 backward colwise test traced 129 G2R calls, 33 G2S calls (<code>N % 128 != 0</code> tails), and 0 CUDA fallback calls.

<b>Not disclosed / out of scope</b>:

- Isolated ablation separating SMEM-free G2R execution from <code>fast_rcp</code> savings on <code>SwiGLU</code> forward.
- End-to-end transformer training step-time or MFU impact.
- Grouped/MoE gated register-resident variant (remains separate).

## Public resources

- Primary PR: [NVIDIA/TransformerEngine#3853](https://github.com/NVIDIA/TransformerEngine/pull/3853) (merged 2026-12-15, commit <code>6f40385</code>)
- Key implementation files: <code>transformer_engine/pytorch/csrc/extensions/cutedsl/quantize_mxfp8_gated_g2r_bidim.py</code>, <code>quantize_mxfp8_gated_g2s.py</code>, <code>quantize_mxfp8_g2r_bidim.py</code>

## Relationship to existing entries

- Extends <mention url="https://app.notion.com/p/02c9479032474c7e8e387fb2e6b7a964">MXFP8 micro-scaling training</mention> by eliminating SMEM staging overhead specifically for Blackwell gated MLP activation/gradient quantization.
- Complements <mention url="https://app.notion.com/p/41395647fb2a8196b4e2dbd28f219737">Fused grouped MXFP8 requantization (rowwise→columnwise in one TMA pass for FP8-dispatched MoE inputs)</mention> and <mention url="https://app.notion.com/p/40095647fb2a81418b3bee458a220be6">Grouped FP8 block-scaling GEMM on Blackwell via MXFP8 scale broadcast (TE GroupedLinear)</mention>, targeting dense/ungrouped gated activations (<code>SwiGLU</code>..<code>situglu</code>) rather than grouped MoE tokens.
- Contrasts with <mention url="https://app.notion.com/p/41c95647fb2a81168f35d92cd0c05270">One-pass staged SwiGLU backward for VeOmni merged-FC1 MoE experts (one Triton pointwise kernel: register-replayed BF16 rounding + packed [dG | dU] store + in-kernel clamp masks)</mention>, which targets Triton MoE BF16 backward rather than dual-axis MXFP8 CuTeDSL quantization.

## Research follow-ups

- [ ] Profile end-to-end LLM pretraining step-time speedup on GB200/GB300 (Llama/Qwen dense MLP shapes with MXFP8 forward+backward).
- [ ] Extend register-resident gated dual-axis quantization to grouped-MoE (<code>*GroupedFusedCastMXFP8*</code>) expert buffers with variable token counts per expert.
- [ ] Disentangle <code>row_takes_fast_rcp</code> vs SMEM elimination gains on <code>SwiGLU</code> vs <code>GeGLU</code> across <code>M = 1024..16384</code>.

## Papers & slides

Companion USENIX-style talk deck (26 logical slides / 30 PDF pages, 17 custom SVG architecture/workflow diagrams + 4 measured matplotlib charts, with Chinese speaker notes):

- <b>Story arc (Plot P1+P3)</b>: Challenges the assumption that dual-axis (<code>1x32</code> rowwise + <code>32x1</code> colwise) MXFP8 gated quantization requires shared-memory staging (<code>G2SKernel</code>). Because an <code>8x32</code> CTA already maps each thread to a <code>4x8</code> tile covering both block axes in registers, <code>quantize_mxfp8_rmem_tile_bidimensional</code> can stream <code>rX0</code>/<code>rX1</code> directly from registers to global memory at up to <code>2.17x</code> (<code>925.15 -> 426.00 us</code>), guarded by exact <code>N%128==0</code> swizzled backward dispatch and per-row <code>min_nan_bf16x2 >= -80</code> fast-reciprocal checks.
- <b>GitHub Deck Folder</b>: [2026-12-25-te-mxfp8-gated-register-cutedsl (branch survey/2026-12-25)](https://github.com/wang-zerui/pretraining-landscape-decks/tree/survey/2026-12-25/decks/infra/2026-12-25-te-mxfp8-gated-register-cutedsl)

<file source="notion-file-block://44195647-fb2a-8137-8755-de3c025dfddd/c2533b7e-c8c0-4bf7-9183-aa7bb46a11a4?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=2026-12-25-te-mxfp8-gated-register-cutedsl.pptx" />

<pdf source="notion-file-block://44195647-fb2a-810c-89c2-d8d65bf18cf3/fd6a705a-9602-4cca-9073-a362df2c4e84?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=2026-12-25-te-mxfp8-gated-register-cutedsl.pdf" />

<image source="notion-file-block://44195647-fb2a-8170-b1e3-ee20f2f1f4df/6a057c48-415f-4c9c-b8e7-602f55672657?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d1_01_hook_gated.svg">
Gated MLP dual-axis MXFP8 quantization pipeline
</image>

<image source="notion-file-block://44195647-fb2a-812d-b65a-ee66d9912c1f/82569407-3268-4913-bec6-6df576078b9b?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d1_02_bg_dual_axis.svg">
Dual-axis 1x32 vs 32x1 layout and forward vs backward width
</image>

<image source="notion-file-block://44195647-fb2a-8187-90f4-ecab4bf866b5/12958937-55c3-4997-a134-7355e8830a14?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d1_03_toy_tile.svg">
Running example tensor shapes and 8x32 CTA 4x8 thread register tile
</image>

<image source="notion-file-block://44195647-fb2a-8109-b5c4-d20a98e17024/162e363d-1ea2-4e73-b3ea-9a7885f579d7?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d1_04_suitor_unfused.svg">
Suitor 1: Unfused gated activation + MXFP8 cast (extra HBM round-trip)
</image>

<image source="notion-file-block://44195647-fb2a-81f9-abf7-f1b8dd23fa06/a4adb146-3898-4d29-9cb5-12e8bf4ca904?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d1_05_suitor_g2s.svg">
Suitor 2: CuTeDSL G2SKernel SMEM staging with proxy fences and barriers
</image>

<image source="notion-file-block://44195647-fb2a-81e5-a797-d642bba10eb9/50270e75-821a-4254-9bd9-943241d0ad65?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d1_06_villain.svg">
Root cause: SMEM round-trips plus per-element IEEE rcp.rn guards
</image>

<image source="notion-file-block://44195647-fb2a-813a-8bdb-f2d70bb2b4aa/3977a0ee-6b0a-4032-b98e-5d9be50cb9ed?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d1_07_dark_dilemma.svg">
Design dilemma: keeping SMEM vs naively dropping guards
</image>

<image source="notion-file-block://44195647-fb2a-8121-986c-e476c433d916/63fdefe5-4df8-41ff-b217-db80dcc4d034?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d1_08_insight.svg">
Core insight: register-resident G2RKernel eliminates SMEM staging
</image>

<image source="notion-file-block://44195647-fb2a-81e1-86a4-fdfd198e9b53/dd68d8df-ccc3-4b48-b390-7753d2168046?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d1_09_overview.svg">
MXFP8GatedQuantizeEntry dispatch and G2RKernel pipeline
</image>

<image source="notion-file-block://44195647-fb2a-8151-8932-fc523ef44bc7/4246c40a-1fd9-4326-9ee4-7cb7c85b3624?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d1_10_q1_problem.svg">
Challenge 1: Orthogonal 1x32 / 32x1 scales and dual backward halves
</image>

<image source="notion-file-block://44195647-fb2a-8158-9217-f66b134082ef/fc4a6ea1-bbc9-466a-94a7-eab4c43c4211?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d1_11_q1_straw.svg">
Strawman rejected: persistent multi-band CTA walk
</image>

<image source="notion-file-block://44195647-fb2a-8177-9644-ee465376b148/3ce10540-9dcb-4878-90ac-da8601f36088?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d1_12_q1_mech.svg">
Mechanism 1: 1 band/CTA bidimensional register quantizer and sequential rX0/rX1 R2G store
</image>

<image source="notion-file-block://44195647-fb2a-81a4-9352-f96b83581bab/3c1b3158-b09a-4b6e-85a8-397bf72752cb?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d1_13_q2_problem.svg">
Challenge 2: 128-column swizzled scale atom alignment on backward \[d\_act \| d\_gate\]
</image>

<image source="notion-file-block://44195647-fb2a-8138-ac25-dc39705f0edf/f9df05b5-813c-4a02-bec4-27d17bcfda7d?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d1_14_q2_mech.svg">
Mechanism 2: N%128==0 dispatch guard, pointer offset layout, and G2SKernel fallback
</image>

<image source="notion-file-block://44195647-fb2a-8194-9044-d95e13686e5f/cd0ed183-1a2d-4d22-8c5e-68cca45f74f4?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d1_15_q3_problem.svg">
Challenge 3: Per-element IEEE sigmoid reciprocal overhead vs extreme-input parity
</image>

<image source="notion-file-block://44195647-fb2a-815e-9780-e83194150bb1/088ee506-481a-4cf3-84eb-4b86d128ae60?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d1_16_q3_mech.svg">
Mechanism 3: Per-row min\_nan\_bf16x2 >= -80 check for guarded fast-rcp
</image>

<image source="notion-file-block://44195647-fb2a-81e6-8524-f16cc8ba4166/c73b46ce-ddcb-443b-88ea-50b825d5040c?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d1_17_together.svg">
End-to-end execution across forward, backward main, and tail fallback calls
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
