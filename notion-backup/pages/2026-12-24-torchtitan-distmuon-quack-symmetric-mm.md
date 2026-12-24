# Shape-and-batch-gated QuACK symmetric GEMM for DistMuon Newton-Schulz (SM10x)

URL: https://app.notion.com/p/44095647fb2a8184b1fefaad43cef1d7?pvs=204

Here is the result of "fetch" for the Page with URL https://app.notion.com/p/44095647fb2a8184b1fefaad43cef1d7 as of 2026-12-24T18:38:22.023Z:
<page url="https://app.notion.com/p/44095647fb2a8184b1fefaad43cef1d7">
<ancestor-path>
<parent-data-source url="collection://ca8e198a-c473-4a1e-9548-62b56f47ff92" name="🏗️ Industrial Pretraining Architecture & Infra Tech Landscape (2026)"/>
<ancestor-2-database url="https://app.notion.com/p/76eec04f21284f68b8fa4d54ff512573" title=""/>
</ancestor-path>
<properties>
{"Category":"Optimizer & Stability","Core Mechanism":"Wires PyTorch Inductor's quack\\_symmetric\\_mm (CuTeDSL symmetric GEMM via ensure\\_cute\\_available) into TorchTitan FlexShard DistMuon (\\_zeropower\\_via\\_newtonschulz in torchtitan/distributed/flex\\_shard/dist\\_[muon.py](http://muon.py)) for the symmetric G = X<i>X\\^T and G\\^2 steps on SM10x Blackwell, keeping the final U</i>X update on torch.baddbmm. A dedicated \\_use\\_quack\\_symmetric\\_mm gate accepts non-HIP CUDA SM10x tensors (capability\\[0\\] == 10) with rows,cols % 8 == 0 and all step coefficients c != 0 when rows >= 4096 (\\_SYMMETRIC\\_MM\\_MIN\\_ROWS) at any batch, or rows >= 3072 (\\_SYMMETRIC\\_MM\\_MIN\\_BATCHED\\_ROWS) with [math.prod](http://math.prod)(batch) >= 8 (<i>SYMMETRIC\\_MM\\_MIN\\_BATCH) to capture batched Kimi K3 routed experts. Transposed tall matrices materialize .contiguous() only after gating passes and multi-dim expert batches flatten via reshape(-1, M, K); scaling factor c is factored into quack(G).add</i>(G, alpha=b/c) and folded into torch.baddbmm(X, U, X, beta=a, alpha=c) to eliminate an extra BF16 rounding.","Granularity":"Technique","Impact / Measured Results":"Kimi K3 compute-only on GB300 (kimi\\_k3\\_dist\\_moe\\_mxfp8\\_gb200\\_512, PP8xFSDP64xEP64, fake PG): PP0 361 -> 295 ms (1.225x, 23/87 calls accepted) and PP4 381 -> 313 ms (1.219x, 25/87 calls). Reduced K3 2xGB300 training (9 layers, dim 7168, 16 experts, FSDP2/EP2, C4, 500 steps): DistMuon step 425 -> 344 ms (1.235x, 14 experts/rank), end-to-end throughput +7% tok/s, loss delta \\<= 0.0070 across all windows (401-500: 1.8153 vs 1.8187). GB300 BF16 5-step NS sweep vs baddbmm: 2048 rows \\[0.62x..1.07x\\], 3072 rows flips at B>=8 (B=1 0.62x -> B=8 1.22x, B=16 1.25x), 4096+ rows 1.12-1.37x. Error vs FP32 ref: 0.8% baseline -> 1.4% naive BF16 -> 0.9% folded baddbmm; 5 repeated GB300 runs & CUDA graphs bitwise identical. NOT disclosed: multi-node 512-GPU step time with collective traffic, .contiguous() peak memory delta, FP16 NS thresholds (#5858).","Layer":"Training Infra","Maturity":"Open-source available","Reference":"https://github.com/pytorch/torchtitan/pull/4781","Source":["TorchTitan","Kimi K3"],"Technique":"Shape-and-batch-gated QuACK symmetric GEMM for DistMuon Newton-Schulz (SM10x)","url":"https://app.notion.com/p/44095647fb2a8184b1fefaad43cef1d7"}
</properties>
<iconMetadata>null</iconMetadata>
<content>
## Core idea

In TorchTitan's FlexShard <code>DistMuon</code> (<code>torchtitan/distributed/flex_shard/dist_muon.py</code>), each optimizer step runs 5 <b>Newton-Schulz (NS)</b> iterations per orthogonalized parameter or expert batch: two symmetric matrix multiplications producing <code>[M, M]</code> Gram matrices (<code>G = X @ X^T</code> and <code>G^2</code>) followed by one general update <code>baddbmm</code>. Previously, PyTorch Inductor's <code>quack_symmetric_mm</code> was not wired cleanly into <code>DistMuon</code>'s runtime shape/layout mix: a naive row-only heuristic (<code>rows >= 4096</code> and contiguous) left Kimi K3's dominant <b>routed-expert batches</b> <code>(14, 2, 3072, 3584)</code> (<code>3072 < 4096</code>) and transposed <b>tall dense weights</b> (e.g. <code>(4608, 4096)</code> transposed to non-contiguous <code>(4096, 4608)</code>) on general <code>baddbmm</code>, yielding <b>\~1.0x</b> speedup on Kimi K3 despite QuACK computing only one triangle of <code>G</code> and <code>G^2</code>.

PR #4781 (merged 2026-12-17, commit <code>6707269</code>) wires <code>torch._inductor.kernel.symmetric_mm.quack_symmetric_mm</code> into <code>_zeropower_via_newtonschulz</code> with three concrete changes:

1. <b>Shape-, batch-, hardware-, and alignment-aware gating (</b><b><code>_use_quack_symmetric_mm</code></b><b>)</b> — Accepts tensors only when <code>device.type == "cuda"</code>, <code>torch.version.hip is None</code>, <code>torch.cuda.get_device_capability(device)[0] == 10</code> (SM10x / Blackwell), <code>torch._inductor.utils.ensure_cute_available()</code> is True, <code>rows % 8 == 0</code> and <code>cols % 8 == 0</code>, every NS step has <code>c != 0</code>, and either <code>rows >= 4096</code> (<code>_SYMMETRIC_MM_MIN_ROWS</code>) at any batch size or (<code>rows >= 3072</code> (<code>_SYMMETRIC_MM_MIN_BATCHED_ROWS</code>) and <code>math.prod(matrices.shape[:-2]) >= 8</code> (<code>_SYMMETRIC_MM_MIN_BATCH</code>)). Rejected shapes take the existing <code>addmm</code>/<code>baddbmm</code> path with bitwise-identical numerics.
2. <b>Post-gate layout normalization & multi-dim batch flattening</b> — Tall matrices (<code>rows > cols</code>) transpose to a non-contiguous view before gating; <code>.contiguous()</code> materialization and <code>reshape(-1, *wide_shape[-2:])</code> flattening (e.g., <code>(14, 2, 3072, 3584)</code> to <code>(28, 3072, 3584)</code>) run <b>only after</b> <code>_use_quack_symmetric_mm</code> returns True, keeping rejected shapes zero-overhead, and reshaping back upon exit.
3. <b>BF16-preserving folded NS polynomial</b> — Because <code>quack_symmetric_mm(G)</code> returns BF16 without fused <code>beta</code>/<code>alpha</code> accumulation, computing <code>b*G + c*G^2</code> first introduces an extra BF16 rounding (raising relative error vs FP32 reference from <code>0.8%</code> to <code>1.4%</code>). Instead, DistMuon computes <code>gram = quack_symmetric_mm(matrices)</code>, then <code>gram_update = quack_symmetric_mm(gram).add_(gram, alpha=b / c)</code>, and folds <code>c</code> into the final <code>torch.baddbmm(matrices, gram_update, matrices, beta=a, alpha=c)</code> FP32 accumulator, bringing FP32 relative error back to <code>0.9%</code>.

## Impact & evaluation boundaries

Measurements reported in [pytorch/torchtitan PR #4781](https://github.com/pytorch/torchtitan/pull/4781):

- <b>Production Kimi K3 compute-only (</b><b><code>kimi_k3_dist_moe_mxfp8_gb200_512</code></b><b>, PP8×FSDP64×EP64, 1 rank under fake PG on GB300, collectives no-op)</b>:
  - PP stage 0: <code>361 ms -> 295 ms</code> (<b>1.225x</b>, <code>23/87</code> calls accepted into QuACK).
  - PP stage 4: <code>381 ms -> 313 ms</code> (<b>1.219x</b>, <code>25/87</code> calls accepted into QuACK).
  - Accepted K3 shapes: routed experts <code>(14, 2, 3072, 3584)</code>, <code>(14, 3072, 3584)</code> and dense weights <code>7168×33792</code>, <code>7168×12288</code>.
- <b>Reduced Kimi K3 2×GB300 training (9 layers, dim 7168, 16 experts, C4 dataset, FSDP2/EP2, seed 42, deterministic mode, 500 steps)</b>:
  - DistMuon optimizer step time: <code>425 ms -> 344 ms</code> (<b>1.235x</b>, 14 experts/rank).
  - End-to-end training throughput: <b>+7% tokens/s</b>.
  - 500-step loss parity (<code>|Δ| <= 0.0070</code> across all reported windows): steps <code>1–10</code>: <code>5.1930 vs 5.1999</code>, <code>11–50</code>: <code>2.7570 vs 2.7550</code>, <code>51–100</code>: <code>2.3564 vs 2.3532</code>, <code>101–200</code>: <code>2.2260 vs 2.2257</code>, <code>201–300</code>: <code>2.0670 vs 2.0740</code>, <code>301–400</code>: <code>1.9436 vs 1.9465</code>, <code>401–500</code>: <code>1.8153 vs 1.8187</code>.
- <b>GB300 BF16 5-step NS shape × batch sweep vs </b><b><code>baddbmm</code></b>:
  - <code>2048</code> rows (<code>B = [1, 2, 4, 8, 16]</code>): <code>[0.62x, 0.61x, 0.70x, 1.02x, 1.07x]</code>.
  - <code>3072</code> rows (<code>B = [1, 2, 4, 8, 16]</code>): <code>[0.62x, 0.99x, 1.11x, 1.22x, 1.25x]</code> (crossover at <code>B >= 8</code>).
  - <code>4096+</code> rows: <code>1.28–1.31x</code> (<code>B=1</code>), <code>1.12–1.36x</code> (<code>B=2</code>), <code>1.27–1.36x</code> (<code>B=4</code>), <code>1.25–1.37x</code> (<code>B=8</code>), <code>1.27x</code> (<code>B=16</code>).
- <b>Referenced SM90 Gram (</b><b><code>bmm</code></b><b> vs QuACK) & single-step NS microbenchmarks</b>: Gram speedup <code>1.65x–2.02x</code> across K3 shapes (<code>1536×7168</code>: <code>0.2650 -> 0.1356 ms</code> / <code>1.95x</code>; <code>7168×12288</code>: <code>9.4786 -> 4.6829 ms</code> / <code>2.02x</code>; <code>3072×3584</code>: <code>0.4954 -> 0.2679 ms</code> / <code>1.85x</code>; <code>3584×3072</code>: <code>0.5681 -> 0.3438 ms</code> / <code>1.65x</code>), translating to <code>1.34x–1.52x</code> per full single NS step (<code>1536×7168</code>: <code>1.34x</code>; <code>3072×3584</code>: <code>1.39x</code>; <code>7168×6144</code>: <code>1.52x</code>) because the third general <code>baddbmm</code> (<code>U * X</code>) stays unchanged.
- <b>Numerical accuracy, determinism & CUDA graphs</b>: vs FP32 reference, baseline <code>addmm</code> is <code>0.8%</code>, naive BF16 <code>b*G + c*G^2</code> is <code>1.4%</code>, folded <code>baddbmm</code> is <code>0.9%</code>. On GB300, 5 repeated runs and CUDA-graph replay vs eager are bitwise identical; debug models (<code>0/13</code> K3 calls, <code>0/8</code> Flash-Next calls accepted) remain bitwise identical.
- <b>Boundaries & NOT disclosed</b>: Restricted to CUDA SM10x (<code>capability[0] == 10</code>), non-ROCm, <code>rows, cols % 8 == 0</code>, and <code>c != 0</code>; calls private PyTorch Inductor APIs (<code>pytorch/pytorch#201396</code>). <b>NOT disclosed</b>: real multi-node 512-GPU end-to-end step time including collective redistribution traffic, peak memory overhead of post-gate <code>.contiguous()</code> copies, FP16 NS thresholds (<code>#5858</code>), or non-SM10x tuning.

## Public resources

- [pytorch/torchtitan PR #4781](https://github.com/pytorch/torchtitan/pull/4781) — "\[DistMuon\] Use QuACK symmetric GEMM in Newton-Schulz on SM10x", merged 2026-12-17 (commit <code>6707269</code>); primary source for gating constants, GB300 sweeps, Kimi K3 compute-only & 2×GB300 training benchmarks.
- [torchtitan/distributed/flex\_shard/dist\_muon.py](https://github.com/pytorch/torchtitan/blob/6707269/torchtitan/distributed/flex_shard/dist_muon.py) — <code>_zeropower_via_newtonschulz</code>, <code>_use_quack_symmetric_mm</code>, <code>_SYMMETRIC_MM_MIN_ROWS</code>, <code>_SYMMETRIC_MM_MIN_BATCHED_ROWS</code>, <code>_SYMMETRIC_MM_MIN_BATCH</code>.
- [tests/unit\_tests/gpu/distributed/flex\_shard/test\_dist\_muon\_symmetric\_mm.py](https://github.com/pytorch/torchtitan/blob/6707269/tests/unit_tests/gpu/distributed/flex_shard/test_dist_muon_symmetric_mm.py) — 4 SM10x unit tests covering shape/batch gating, tall contiguous views, <code>b/c</code> folding, and CUDA-graph replay determinism.
- Related tracking issues/PRs: <code>pytorch/pytorch#201396</code> (public Inductor symmetric GEMM API), <code>pytorch/torchtitan#5858</code> (FP16 NS gating).

## Relationship to existing entries

This entry accelerates the <b>per-matrix Newton-Schulz compute kernel</b> inside TorchTitan FlexShard <code>DistMuon</code>, complementing <mention url="https://app.notion.com/p/40a95647fb2a81338bd2fd68b40814af">Fixed-work-seeded DistMuon chunk placement (one LPT ledger over Owned/Shard/BlockShard Newton-Schulz chunks)</mention> which balances <i>which rank</i> executes each NS chunk. At the kernel level, it contrasts with <mention url="https://app.notion.com/p/42495647fb2a8196a8f3f2e19db65c84">Fused batched Newton-Schulz step on SM100 (one persistent kernel: symmetric-triangle Gram/polynomial tiles + per-tile ready-bit dataflow + in-reduction linear term; DeepGEMM experimental.batched_bf16_newton_schulz)</mention> (which fuses the entire NS step into a single persistent SM100 kernel in DeepGEMM, whereas TorchTitan keeps Inductor's unfused <code>quack_symmetric_mm</code> + <code>torch.baddbmm</code> with a shape/batch heuristic gate and algebraic <code>b/c</code> folding). It also pairs with expert-batching and owner-compute Muon designs in <mention url="https://app.notion.com/p/40195647fb2a8194a904e57b92268455">Shape-batched, chunk-streamed Newton-Schulz for MoE experts (LayerShardedMuon local NS)</mention>, <mention url="https://app.notion.com/p/40095647fb2a812aa9c2d025cc885707">FsdpMuon: Muon with sharded momentum and owner-compute orthogonalization (Megatron-FSDP v2)</mention>, and the broader <mention url="https://app.notion.com/p/9069ea0863a741658d052a19a186169b">Distributed engineering of Muon at scale</mention> track.

## Research follow-ups

- [ ] Measure full 512-GPU GB200/GB300 multi-node step-time savings with real FlexShard all-to-all redistribution traffic included.
- [ ] Quantify peak HBM footprint from post-gate <code>.contiguous()</code> copies on transposed tall dense weights across bucket sizes.
- [ ] Benchmark and re-tune <code>rows >= 3072</code> / <code>batch >= 8</code> crossover points for FP16 Newton-Schulz (<code>#5858</code>) and SM90 Hopper hardware.
- [ ] Migrate from private <code>torch._inductor.kernel.symmetric_mm.quack_symmetric_mm</code> to the public PyTorch API tracked in <code>pytorch/pytorch#201396</code>, and compare against DeepGEMM <code>batched_bf16_newton_schulz</code> on identical Kimi K3 shapes.

## Papers & slides

Companion deck (USENIX talk style, 26 logical slides / 30 PDF pages with build states, Chinese speaker notes; 17 SVG diagrams + 4 matplotlib PNG evaluation charts). Story card: P2 unnoticed fact (+ P4 old dream, new substrate) — stock compiler heuristics yield \~1.0x on Kimi K3 DistMuon because they reject batched <code>3072×3584</code> experts and non-contiguous tall transposes → shape+batch gate (<code>>=4096</code> or <code>>=3072 & B>=8</code>), post-gate <code>.contiguous()</code> + batch flatten, and <code>b/c</code>-folded <code>baddbmm</code> achieve 1.235x DistMuon step (<code>425 -> 344 ms</code>) and +7% tok/s on 2×GB300.

<image source="notion-file-block://44095647-fb2a-81ac-82b3-f02a3ee67b70/dedf7353-6081-4e0d-895b-b5f4a8b80568?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d1_01_hook_ns.svg">
Hook: DistMuon pipeline — gather shards, run 5-step Newton-Schulz, scatter updates
</image>

<image source="notion-file-block://44095647-fb2a-8102-ae8e-fdd56d18906e/b4a1abd0-e691-4b59-a138-bb3a5595ed89?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d1_02_bg_ns_loop.svg">
Background: One Newton-Schulz step — G = X<i>X\^T and G\^2 are symmetric \[M x M\]; only U</i>X is general
</image>

<image source="notion-file-block://44095647-fb2a-810e-81e1-e39b6b100143/15435fcb-679b-4c40-988a-5c9687da3957?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d1_03_toy_shapes.svg">
Background (running example): E\_batch (14,2,3072,3584), W\_tall (4608,4096), and W\_small (2048,4096)
</image>

<image source="notion-file-block://44095647-fb2a-8170-b41c-efbdafb899e1/8c7a6658-15d0-4888-8af4-ee920a85cb68?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d1_04_suitor_baddbmm.svg">
Suitor 1: General baddbmm computes both triangles, paying 2x Gram FLOPs
</image>

<image source="notion-file-block://44095647-fb2a-8172-8d62-d535325258da/148474fd-fbc8-4794-a184-0ca056eec818?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d1_05_suitor_inductor.svg">
Suitor 2: Stock Inductor heuristic (rows>=4096 and contiguous) rejects E\_batch and W\_tall
</image>

<image source="notion-file-block://44095647-fb2a-818e-94f8-d3bd2549dd71/478e1aaf-e843-4e56-9daa-e0ff2687f753?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d1_06_villain_gate.svg">
Villain: Blind shape-and-layout gating blocks Kimi K3's dominant tensors into baddbmm
</image>

<image source="notion-file-block://44095647-fb2a-81fb-8a93-d56ed6b89fa1/f5d89b63-8c76-489f-9a17-468f8ce61de9?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d1_07_dark_dilemma.svg">
Dark moment: (a) lowering gate hurts small shapes (0.62x on 2048 B=1); (b) keeping gate stalls K3 (\~1.0x)
</image>

<image source="notion-file-block://44095647-fb2a-81d2-a54c-d1f8f8fb1031/eebdf239-6e33-408e-8467-ee486ce8cd39?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d1_08_insight.svg">
Insight: Existing stock gate vs Ours shape-and-batch gate unlocking E\_batch and W\_tall
</image>

<image source="notion-file-block://44095647-fb2a-81e5-99c1-d3cadca9db40/958a8f83-0317-4afa-b00b-b5d9d5523522?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d1_09_overview.svg">
Overview: DistMuon three-stage symmetric Newton-Schulz pipeline in dist\_[muon.py](http://muon.py)
</image>

<image source="notion-file-block://44095647-fb2a-8134-9b50-f0377330c1a9/ba502d0a-199b-4515-80ad-607095de34f5?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d1_10_q1_problem.svg">
Quest 1 problem: E\_batch (14,2,3072,3584) has 3072 \< 4096 rows and fails row-only gating
</image>

<image source="notion-file-block://44095647-fb2a-81f6-b873-e212a9f8a432/b7888663-78a4-4dcd-b84c-47f35fac2ca1?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d1_11_q1_straw.svg">
Quest 1 strawman: Unconditional QuACK drops small shapes to 0.62x and triggers silent fallback math
</image>

<image source="notion-file-block://44095647-fb2a-810c-b68b-cf961cbba019/65d60b1c-5c87-4a9a-8cb1-09e14ec2c0cb?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d1_12_q1_mech_s3.svg">
Quest 1 mechanism: \_use\_quack\_symmetric\_mm gates by SM10x, CuTe, %8 alignment, rows, batch >= 8, and c != 0
</image>

<image source="notion-file-block://44095647-fb2a-8121-b55a-ebb97f24635a/9a076c6d-f780-42fa-a87d-acd2a89804fd?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d1_13_q2_problem.svg">
Quest 2 problem: Transposing W\_tall (4608,4096) creates non-contiguous stride (1, 4608)
</image>

<image source="notion-file-block://44095647-fb2a-8108-a5a7-ff8f4440f2f7/dd76a26d-f936-440f-9acb-f8b8bf771aba?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d1_14_q2_mech_s2.svg">
Quest 2 mechanism: Materialize .contiguous() post-gate and flatten 4D expert batches via reshape(-1, M, K)
</image>

<image source="notion-file-block://44095647-fb2a-81bb-92b0-d7d184f10ef4/49acf20c-bd62-4f60-9e42-6a7f35d5a915?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d1_15_q3_problem.svg">
Quest 3 problem: Naive QuACK returns BF16 G\^2 before b<i>G + c</i>G\^2, raising FP32 error from 0.8% to 1.4%
</image>

<image source="notion-file-block://44095647-fb2a-81a0-8fde-e45dd2deb756/db1001a2-b3b4-4510-9f28-fc427af618f3?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d1_16_q3_mech_s2.svg">
Quest 3 mechanism: Scale G by b/c via .add\_(G, alpha=b/c) and fold alpha=c into final baddbmm (0.9% error)
</image>

<image source="notion-file-block://44095647-fb2a-8136-974c-db83704d7b70/baf75482-ccbe-4965-9206-c09b2e398c4d?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d1_17_together.svg">
Putting it together: End-to-end routing of E\_batch, W\_tall, and W\_small through DistMuon NS
</image>

GitHub backup folder: [decks/infra/2026-12-24-torchtitan-distmuon-quack-symmetric-mm](https://github.com/wang-zerui/pretraining-landscape-decks/tree/main/decks/infra/2026-12-24-torchtitan-distmuon-quack-symmetric-mm)

<file source="notion-file-block://44095647-fb2a-8159-9f45-cf14e0303c74/f026b828-b4b9-4f1c-9d8e-c6be8e3fc8ca?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=2026-12-24-torchtitan-distmuon-quack-symmetric-mm.pptx" />

<pdf source="notion-file-block://44095647-fb2a-8178-a492-df0a4355de79/ce2175bd-6b86-49c9-be88-35d3d0757815?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=2026-12-24-torchtitan-distmuon-quack-symmetric-mm.pdf" />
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
