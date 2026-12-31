# Corner-based block classification for packed causal FlexAttention (TorchTitan)

URL: https://app.notion.com/p/44795647fb2a815e9217c7d07cc809d8

Here is the result of "fetch" for the Page with URL https://app.notion.com/p/44795647fb2a815e9217c7d07cc809d8 as of 2026-12-31T18:31:09.526Z:
<page url="https://app.notion.com/p/44795647fb2a815e9217c7d07cc809d8">
<ancestor-path>
<parent-data-source url="collection://ca8e198a-c473-4a1e-9548-62b56f47ff92" name="🏗️ Industrial Pretraining Architecture & Infra Tech Landscape (2026)"/>
<ancestor-2-database url="https://app.notion.com/p/76eec04f21284f68b8fa4d54ff512573" title=""/>
</ancestor-path>
<properties>
{"Category":"Attention Kernels","Core Mechanism":"Adds \\_packed\\_causal\\_block\\_mask(positions, <i>, block\\_size, separate\\_full\\_blocks, compute\\_dq\\_write\\_order, window\\_size=None) in torchtitan/models/common/attention/</i>[<i>attention.py</i>](http://attention.py)<i>, wired into </i>[<i>FlexInnerAttention.Config.build</i>](http://FlexInnerAttention.Config.build)<i>\\_attention\\_metadata and </i>[<i>SlidingWindowFlexInnerAttention.Config.build</i>](http://SlidingWindowFlexInnerAttention.Config.build)<i>\\_attention\\_metadata. Because each packed causal row q attends to a contiguous interval \\[lower(q), q\\] with nondecreasing lower(q) = max(doc\\_start\\[q\\], q - W + 1) (+1 if window\\_size), every square aligned block is Empty iff top-right corner A=(q\\_first, kv\\_last) is masked and Full iff bottom-left corner B=(q\\_last, kv\\_first) is visible (4,096x fewer predicate pairs per 128x128 block, derived: 128</i>128/4). It constructs corner\\_token(i) = (i // 2) \\* q\\_size + (i % 2) \\* (q\\_size - 1) over corner\\_len = 2 \\* (seq\\_len // q\\_size), runs create\\_attention\\_mask(corner\\_mask\\_mod, ..., BLOCK\\_SIZE=2), and constructs BlockMask(seq\\_lengths=(seq\\_len, seq\\_len), ..., BLOCK\\_SIZE=(q\\_size, kv\\_size), mask\\_mod=mask\\_mod, dq\\_write\\_order=..., ...) with safe fallbacks when q\\_size != kv\\_size or q\\_size \\<= 2 or seq\\_len % q\\_size != 0.","Granularity":"Technique","Impact / Measured Results":"1x NVIDIA H20 (PyTorch 2.15.0+cu132, Triton 3.9.0, Muse Glimmer debug, packed C4, ctx 4,096): isolated build\\_attention\\_metadata median (100 calls) drops 8.001 -> 6.192 ms (-22.61%) at 32,768 tok (Sliding 4.156 -> 3.211 ms, Global 4.027 -> 3.202 ms) and 58.965 -> 23.735 ms (-59.75%) at 131,072 tok (Sliding 31.539 -> 12.019 ms / -61.9% derived, Global 27.900 -> 12.019 ms / -56.9% derived); profiler mask kernels drop 1.797 -> 0.004 ms (-99.8% derived) with zero extra graph breaks/recompiles; Trainer preloaded median 45.736 -> 43.944 ms (-3.92% ABBA) / 45.748 -> 43.954 ms (-3.92% BAAB), normal loading median -3.78%/-3.80% (8-run wall +0.54%, phase-timer repeat wall -3.51%/-3.42%). 1x A800 preloaded Trainer drops 50.24 -> 48.35 ms (-3.76%) at 32,768 tok and 197.94 -> 160.44 ms (-18.95%) at 131,072 tok; normal-loading A800 regressed +13.38% (32 steps ABBA) / +3.98% (96 steps BAAB, unexplained). 8-layer synthetic decoder: -3.15% at 131,072 tok, -6.52% at 196,608 tok (W=4,096) with bitwise-exact weights/grads (65 CPU tests + 304-step H20 hashes matched). No distributed Trainer run; flex\\_flash backward unverified.","Layer":"Training Infra","Maturity":"Open-source available","Reference":"https://github.com/pytorch/torchtitan/pull/6930","Source":["TorchTitan"],"Technique":"Corner-based block classification for packed causal FlexAttention (TorchTitan)","url":"https://app.notion.com/p/44795647fb2a815e9217c7d07cc809d8"}
</properties>
<iconMetadata>null</iconMetadata>
<content>
## Core idea

Under PyTorch FlexAttention, packing multiple documents into a single sequence (<code>positions</code>) combines causal masking, document boundaries (<code>get_efficient_causal_mask_mod_for_packed_document(positions)</code>), and optional sliding windows (<code>window_size</code>). Calling <code>create_block_mask</code> directly runs a general black-box sweep over every <code>(q, kv)</code> pair inside each <code>(q_size, kv_size)</code> tile (e.g., 16,384 predicate evaluations per 128×128 block), creating a classification bottleneck as sequence length scales.

TorchTitan PR #6930 introduces <code>_packed_causal_block_mask(positions, *, block_size, separate_full_blocks, compute_dq_write_order, window_size=None)</code> in <code>torchtitan/models/common/attention/attention.py</code>, invoked by both <code>FlexInnerAttention.Config.build_attention_metadata</code> and <code>SlidingWindowFlexInnerAttention.Config.build_attention_metadata</code>:

1. <b>Corner-exact classification via row-interval monotonicity</b>: For packed causal attention (with or without a sliding window), each query row <code>q</code> attends to a contiguous key interval <code>[lower(q), q]</code> where <code>lower(q) = max(doc_start[q], q - window_size + 1)</code> (or <code>doc_start[q]</code> when unbounded) is nondecreasing with <code>q</code>. On any square aligned block <code>[q_first..q_last] × [kv_first..kv_last]</code>, the block is <b>Empty</b> iff the top-right corner <code>A = (q_first, kv_last)</code> is masked, and <b>Full</b> iff the bottom-left corner <code>B = (q_last, kv_first)</code> is visible — otherwise <b>Partial</b>. Testing only the 2×2 corner grid reduces predicate work from <code>128 × 128 = 16,384</code> to <code>2 × 2 = 4</code> pairs per block (<b>4,096× fewer pairs</b>, derived).
2. <b>Sequence shrinking via </b><b><code>corner_token(i)</code></b>: Rather than re-implementing Triton block-mask generation or dQ write-order kernels, <code>_packed_causal_block_mask</code> defines <code>corner_token(i) = (i // 2) * q_size + (i % 2) * (q_size - 1)</code> over <code>corner_len = 2 * (seq_len // q_size)</code>, wraps the true mask predicate into <code>corner_mask_mod</code>, and delegates to PyTorch's compiled <code>create_attention_mask(corner_mask_mod, 1, None, corner_len, corner_len, BLOCK_SIZE=2, **mask_options)</code>. This produces exact block sparsity, full-block separation, and backward <code>dq_write_order</code> indices on a shrunk <code>2×</code>-per-block axis.
3. <b>Direct public </b><b><code>BlockMask(...)</code></b><b> lifting & safe fallbacks</b>: To avoid re-triggering internal tensor transposes from in-place field mutation, the helper constructs a fresh <code>BlockMask(seq_lengths=(seq_len, seq_len), kv_num_blocks=..., kv_indices=..., full_kv_num_blocks=..., full_kv_indices=..., BLOCK_SIZE=(q_size, kv_size), mask_mod=mask_mod, dq_write_order=..., dq_write_order_full=..., dq_kv_order=..., dq_kv_order_spt=...)</code> directly from the corner tensors while re-attaching the original full-resolution <code>mask_mod</code>. It cleanly falls back to standard <code>create_block_mask</code> whenever <code>q_size != kv_size or q_size &lt;= 2 or seq_len % q_size != 0</code> (e.g., rectangular 256×128 <code>flex_flash</code> tiles or Muse Spark SWA shapes), and leaves post-Context-Parallelism permutation rebuilds unchanged.

## Impact & evaluation boundaries

- <b>1× NVIDIA H20 isolated metadata benchmark (PyTorch 2.15.0+cu132, Triton 3.9.0, Muse Glimmer debug config, FlexAttention, packed C4 with ctx 4,096; baseline </b><b><code>429b33b</code></b><b> vs PR </b><b><code>3d7b945</code></b><b>; median over 100 calls after 24 warmups)</b>:
  - <b><code>32,768</code></b><b> tokens</b>: Sliding <code>4.156 -> 3.211 ms</code>; Global <code>4.027 -> 3.202 ms</code>; Both combined <code>8.001 -> 6.192 ms</code> (<b>−22.61%</b>).
  - <b><code>131,072</code></b><b> tokens</b>: Sliding <code>31.539 -> 12.019 ms</code> (<b>−61.9%</b>, derived); Global <code>27.900 -> 12.019 ms</code> (<b>−56.9%</b>, derived); Both combined <code>58.965 -> 23.735 ms</code> (<b>−59.75%</b>).
  - <b>GPU profiler (steps 139–143 at </b><b><code>32,768</code></b><b> tokens)</b>: The two classification kernels drop <code>1.797 -> 0.004 ms</code> (<b>−99.8%</b>, derived); all mask-linked GPU kernels drop <code>7.622 -> 5.829 ms</code> (<code>~1.79 ms</code> saved); forward/backward compute stays flat (<code>39.046 -> 39.120 ms</code>) with zero extra graph breaks or recompiles.
- <b>1× H20 end-to-end Trainer (</b><b><code>32,768</code></b><b> tokens, 48 warmup + 256 timed steps)</b>:
  - <b>Preloaded batches</b>: ABBA median step <code>45.736 -> 43.944 ms</code> (<b>−3.92%</b>), wall <code>45.761 -> 43.975 ms</code> (<b>−3.90%</b>); BAAB median step <code>45.748 -> 43.954 ms</code> (<b>−3.92%</b>), wall <code>45.775 -> 43.983 ms</code> (<b>−3.91%</b>).
  - <b>Normal streaming data loader</b>: ABBA median step <code>45.929 -> 44.195 ms</code> (<b>−3.78%</b>), wall <code>46.604 -> 48.670 ms</code> (<code>+4.43%</code>); BAAB median step <code>45.844 -> 44.100 ms</code> (<b>−3.80%</b>), wall <code>46.567 -> 45.001 ms</code> (<b>−3.36%</b>); across all 8 runs wall <code>46.586 -> 46.836 ms</code> (<code>+0.54%</code>).
  - <b>Phase-timer repeat (1,024 steps)</b>: Mask construction drops <code>7.839 -> 6.049 ms</code> while fwd/bwd stays <code>37.694 -> 37.621 ms</code>, yielding <b>−3.51%</b> (ABBA) and <b>−3.42%</b> (BAAB) wall speedup.
- <b>1× A800 end-to-end Trainer (PyTorch 2.15.0+cu132, same recipe)</b>:
  - <b>Preloaded C4</b>: <code>32,768</code> tokens <code>50.24 -> 48.35 ms</code> (<b>−3.76%</b>); <code>131,072</code> tokens <code>197.94 -> 160.44 ms</code> (<b>−18.95%</b>).
  - <b>Normal loading (unexplained regression)</b>: <code>32,768</code> tokens ABBA (32 steps) <code>100.85 -> 114.34 ms</code> (<code>+13.38%</code>) and BAAB (96 steps) <code>110.70 -> 115.11 ms</code> (<code>+3.98%</code>).
- <b>8-layer synthetic decoder & numerical parity</b>: Median step time drops <b>−3.15%</b> at <code>131,072</code> tokens (full causal) and <b>−6.52%</b> at <code>196,608</code> tokens (<code>window_size=4,096</code>, 10 steps/case), with bitwise-identical weights and gradients. All <b>65 CPU tests</b> passed on PyTorch <code>2.17.0.dev20261222</code>, and 304-step H20 parameter/gradient hashes matched exactly.
- <b>Evaluation boundaries & unverified gaps</b>: No multi-GPU distributed Trainer benchmark was reported; <code>flex_flash</code> backward path remains unverified (currently falls back on 256×128 rectangular tiles); normal-loading wall-time regression on A800 (<code>+3.98%</code> to <code>+13.38%</code>) is unexplained by the kernel profile and attributed to loader/system variance in the PR notes.

## Public resources

- Primary PR: [pytorch/torchtitan#6930 — Classify packed causal FlexAttention BlockMasks via 4 corners](https://github.com/pytorch/torchtitan/pull/6930) (commits <code>dd80379</code> / <code>3d7b945</code>, merged 2026-12-31)
- Implementation: <code>torchtitan/models/common/attention/attention.py</code> (<code>_packed_causal_block_mask</code>, <code>FlexInnerAttention.Config.build_attention_metadata</code>, <code>SlidingWindowFlexInnerAttention.Config.build_attention_metadata</code>, <code>get_efficient_causal_mask_mod_for_packed_document</code>)

## Relationship to existing entries

- Runs directly in the attention-metadata construction phase alongside TorchTitan's batching/CP stack: <mention url="https://app.notion.com/p/42695647fb2a8132aff8ee259a3e7bbd">Cost-ordered microbatch windows for DP load balance (attention cost ΣL² read from positions; LocalBalancer sorts each rank's window heaviest first, GlobalBalancer all-gathers costs over gloo and moves rows keep-local on the loader thread; TorchTitan MicrobatchBalancer)</mention>, <mention url="https://app.notion.com/p/42895647fb2a81d08297f69f55293a77">Head-chunked CP linear attention + in-place SwiGLU backward for long-context peak memory (chunk_heads runs GDN/KDA on contiguous key-head groups as strided views; FusedSwiGLU writes d(gate_up) over the dead gate_up; TorchTitan num_head_chunks)</mention>, and <mention url="https://app.notion.com/p/3fe95647fb2a8197a405d13a4922a373">Packed THD context parallelism for DeepSeek-V4 hybrid attention (boundary exchange + gathered compressed KV)</mention>.
- Addresses metadata overhead introduced by variable-length packed causal masking in <mention url="https://app.notion.com/p/5cfd3adb77f74e0c8d09435a3af5d9b3">Dynamic batching / sequence packing</mention> without altering FlexAttention kernel execution or dQ write-order semantics.

## Research follow-ups

- [ ] Benchmark distributed multi-GPU Context Parallelism (CP) runs to isolate mask construction vs. post-CP permutation rebuild overhead at 131K–512K sequence lengths.
- [ ] Investigate rectangular tile corner extensions (e.g., 256×128 <code>flex_flash</code>) and verify backward <code>flex_flash</code> correctness.
- [ ] Pin down the source of A800 normal-dataloader wall-time variance vs. preloaded runs under long-context packed schedules.

## Papers & slides

- GitHub deck folder: [2026-12-31-torchtitan-corner-packed-causal-blockmask](https://github.com/wang-zerui/pretraining-landscape-decks/tree/main/decks/infra/2026-12-31-torchtitan-corner-packed-causal-blockmask)
- Companion deck (<code>.pptx</code> and <code>.pdf</code>):

<file source="notion-file-block://44795647-fb2a-8181-b97d-f5d2205ba132/77a6cdbf-67b9-4555-b8f3-694fe66a7367?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=2026-12-31-torchtitan-corner-packed-causal-blockmask.pptx" />

<pdf source="notion-file-block://44795647-fb2a-81bc-ac9b-d3373fbcd7ec/34772598-5b4e-4ef3-89f1-b93c8d967814?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=2026-12-31-torchtitan-corner-packed-causal-blockmask.pdf" />

### Slide architecture & mechanism figures

<image source="notion-file-block://44795647-fb2a-81b4-b7d9-dd945dd9d8fc/cb96bf56-13bc-4c96-9c27-7ebf634d143b?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d2_01_hook.svg">
131K Packed Causal Mask Construction Hook
</image>

<image source="notion-file-block://44795647-fb2a-817f-9261-ea7e9703d4e1/32e34da9-2ac0-4e9d-bc1b-44215744abad?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d2_02_bg_toy.svg">
Running Toy Example: Packed 16-Token Sequence (Doc 0 + Doc 1)
</image>

<image source="notion-file-block://44795647-fb2a-81f1-bfc6-eb51459039b4/cfd8cd00-2b2b-41f2-be3d-ea13e99c122e?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d2_03_bg_baseline.svg">
Baseline FlexAttention create\_block\_mask Exhaustive B\^2 Sweep
</image>

<image source="notion-file-block://44795647-fb2a-816a-b8dd-f37f0212730e/98e2cf7a-fa51-4e6a-9067-5284e0c4c114?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d2_04_suitor_full_sweep.svg">
Suitor 1: Full-Block Sweep (Exhaustive B\^2 Checks)
</image>

<image source="notion-file-block://44795647-fb2a-81af-a43c-de04fad5911c/b6f81fa6-0ccf-484c-8842-2b6080757526?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d2_05_suitor_no_sep.svg">
Suitor 2: Skip Full-Block Split (Loses Fast Path)
</image>

<image source="notion-file-block://44795647-fb2a-8104-b750-f8b625542f4c/cd5d4c43-344c-4229-a8f5-53b64d1feb78?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d2_06_villain.svg">
Structural Culprit: Blind Pairwise Sweep Ignores Monotone Interval
</image>

<image source="notion-file-block://44795647-fb2a-810c-97be-ea8c822d0ecd/283dd79d-9817-4288-9cc8-395885a89954?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d2_07_dark_dilemma.svg">
Design Dilemma: Exhaustive B\^2 Sweep vs. Unsplit / Coarse Mask
</image>

<image source="notion-file-block://44795647-fb2a-81e3-951c-d21833801971/c2b5e6ef-5cbf-4962-9420-97a1feda7db2?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d2_08_insight.svg">
Insight: 2x2 Corner Reduction Reproduces Identical BlockMask
</image>

<image source="notion-file-block://44795647-fb2a-8152-8dc8-f281d0a2be9d/703f74b1-699a-4f9d-aab6-fe1516c96c1f?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d2_09_overview.svg">
\_packed\_causal\_block\_mask Architecture in TorchTitan
</image>

<image source="notion-file-block://44795647-fb2a-8143-bc36-fbe35828e245/c77ab179-85d3-4cc5-b19d-97ce831d2833?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d2_10a_q1_problem.svg">
Quest 1 Problem: Why Corners Fail for Arbitrary Masks
</image>

<image source="notion-file-block://44795647-fb2a-81a3-b68b-ca38745d6133/b8ede29b-d87f-4d8d-8827-96b37cfafbc8?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d2_10_q1_mech.svg">
Quest 1 Mechanism: Four Corners Uniquely Classify Any Below-Diagonal Block
</image>

<image source="notion-file-block://44795647-fb2a-81a0-bbb4-c8acb591e446/5eec46e0-6ebb-4a4b-bd4a-8eb6330e6f0f?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d2_11a_q2_problem.svg">
Quest 2 Problem: Running create\_attention\_mask Directly Still Sweeps B\^2 Tokens
</image>

<image source="notion-file-block://44795647-fb2a-81d8-8ba7-c7121c126874/679a3681-0de6-42c8-a797-a5e9c7874ed9?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d2_11_q2_mech.svg">
Quest 2 Mechanism: corner\_token() Shrinks Sequence Before create\_attention\_mask
</image>

<image source="notion-file-block://44795647-fb2a-818d-9f77-e6722bf84fa9/b3dc990b-0d0e-4fee-9a9c-6f0288b6b2f0?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d2_12a_q3_problem.svg">
Quest 3 Problem: Mismatched BlockMask Fields & Unsafe Shapes
</image>

<image source="notion-file-block://44795647-fb2a-81b7-8335-d23af6cb0652/afffec92-8618-4b7c-89cb-6ab5e38aa41f?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d2_12_q3_mech.svg">
Quest 3 Mechanism: Direct BlockMask Construction and Safe Fallbacks
</image>

<image source="notion-file-block://44795647-fb2a-8153-98e7-c3f7a9958c19/07b1ef39-88f4-44ba-9195-0811333bd4e2?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d2_13_together.svg">
End-to-End Packed Causal Flow on 16-Token Toy (B = 4)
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
