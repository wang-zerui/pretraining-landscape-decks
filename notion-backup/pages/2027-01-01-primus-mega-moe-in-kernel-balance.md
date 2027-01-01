# In-kernel expert balance for fused MegaMoE (Primus turbo_mega_moe_balance)

URL: https://app.notion.com/p/44895647fb2a81c5a10ad44fbe11afdf

Here is the result of "fetch" for the Page with URL https://app.notion.com/p/44895647fb2a81c5a10ad44fbe11afdf as of 2027-01-01T18:36:52.423Z:
<page url="https://app.notion.com/p/44895647fb2a81c5a10ad44fbe11afdf">
<ancestor-path>
<parent-data-source url="collection://ca8e198a-c473-4a1e-9548-62b56f47ff92" name="🏗️ Industrial Pretraining Architecture & Infra Tech Landscape (2026)"/>
<ancestor-2-database url="https://app.notion.com/p/76eec04f21284f68b8fa4d54ff512573" title=""/>
</ancestor-path>
<properties>
{"Category":"Expert-Parallel Communication","Core Mechanism":"Wraps Primus-Turbo's fused MegaMoE kernel in MegaMoEBalancedExperts (primus/backends/megatron/core/extensions/mega\\_[moe.py](http://moe.py)) to dynamically lend hot expert weights into idle peer slots inside a single fused\\_mega\\_moe call (--turbo-mega-moe-balance, --turbo-mega-moe-balance-slots 4, --turbo-mega-moe-balance-max-lend 8, keeping Primus-Turbo's min\\_gain\\_permille 10% threshold). InKernelBalance schedules gather=True exclusively on the final microbatch (next\\_microbatch == get\\_num\\_microbatches() - 1) so peer-slot gradients accumulate locally across earlier microbatches and return to owners before backward dW completes and DDP hooks fire, while gating non-training or no-grad passes (eval, PP warmup, activation recomputation pass 1) to staged super().forward() and clearing w1/w2.grad\\_added\\_to\\_main\\_grad before balanced execution. Lifecycle wrappers in mega\\_moe\\_[patches.py](http://patches.py) invoke advance\\_weight\\_generation() after optimizer.step() (since precision-aware optimizers update BF16 weights without bumping w.\\_version), call restart\\_balance\\_counts()/check\\_grads\\_gathered() around forward\\_backward\\_func, and drain pending RCCL grad reduce-scatters (finish\\_issued\\_grad\\_reduce) inside before\\_backward\\_stage() so 85,472 B RCCL kernels cannot overlap 278,528 B MegaMoE backward kernels inside gfx1250's 327,680 B CU LDS.","Granularity":"Technique","Impact / Measured Results":"4x AMD Instinct MI455X (gfx1250, EP=4, TP=1, BF16, 4-layer DeepSeek-V3 proxy with synthetic routing, PR #1722 context): +10.22% tokens/s/GPU under skewed routing (router bias std=1.0), -2.43% tokens/s/GPU under uniform routing (std=0), and within 0.16% step time of baseline with matching training loss when balance is off. 4x MI455X Muse Spark 816B-A42B 4-layer EP4 proxy (mi455x\\_v11, BF16, GBS 48, mean of iters 3-30, PR #1801): MegaMoE stack improves 1.000 -> 0.914 step time (+9.4% tokens/s/GPU) and DeepEP improves 1.000 -> 0.902 (+10.9% tokens/s/GPU), alongside companion fused Adam+clip (#1775: -10% optimizer GPU time) and post-expert norm (#1776: -41% kernel time). Strict validation limits apply: gfx1250 only, use\\_turbo\\_mega\\_moe=True, bf16=True, turbo\\_mega\\_moe\\_precision=bf16, add\\_bias\\_linear=False, 1 \\< EP \\<= 8, TP=1; rejects CUDA graphs, delay\\_wgrad\\_compute, deepseek\\_v4, patch\\_zero\\_bubble, patch\\_primus\\_pipeline, enable\\_odc\\_lb\\_mini, and moe\\_replica (#1508). Internal Primus-Turbo#959 FlyDSL/C++ kernel source and multi-node long-run convergence curves are not disclosed in PR #1801.","Layer":"Training Infra","Maturity":"Open-source available","Reference":"https://github.com/AMD-AGI/Primus/pull/1801","Source":["Primus"],"Technique":"In-kernel expert balance for fused MegaMoE (Primus turbo\\_mega\\_moe\\_balance)","url":"https://app.notion.com/p/44895647fb2a81c5a10ad44fbe11afdf"}
</properties>
<iconMetadata>null</iconMetadata>
<content>
## Core idea

Under Primus-Turbo's fused MegaMoE path (<code>fused_mega_moe</code>), dispatch, <code>FC1</code>, activation, <code>FC2</code>, and combine execute inside a single fused GPU op rather than across separate Python dispatcher boundaries (<code>DeepEP</code> + <code>GroupedGEMM</code>). As a result, external replica routers such as <code>ReplicaRouter</code> (<code>AMD-AGI/Primus#1508</code>) cannot intercept intermediate dispatched token counts, and any skewed expert leaves overloaded EP ranks blocking lighter peers behind a single kernel barrier.

Primus PR <code>#1801</code> (commit <code>17f730d</code>, integrating <code>#1722</code> <code>turbo_mega_moe_balance</code> and companion <code>AMD-AGI/Primus-Turbo#959</code>) wraps fused MegaMoE in <code>MegaMoEBalancedExperts(MegaMoEExperts)</code> (<code>primus/backends/megatron/core/extensions/mega_moe.py</code>) and adds step-scoped lifecycle synchronization (<code>primus/backends/megatron/patches/turbo/mega_moe_patches.py</code>):

1. <b>In-kernel hot-expert weight lending</b>: <code>InKernelBalance.__call__</code> configures <code>BalanceConfig(layer=layer, slots=turbo_mega_moe_balance_slots, max_lend=turbo_mega_moe_balance_max_lend)</code> (defaults: <code>slots=4</code>, <code>max_lend=8</code>, and Primus-Turbo's default <code>min_gain_permille</code> skipping lending unless the busiest rank's load drops by at least 10% of mean load). Idle peer ranks host temporary copies of hot experts inside their pre-allocated <code>slots</code> buffers during the same <code>fused_mega_moe</code> kernel invocation.
2. <b>Gradient-gated counting and step-tied generations</b>: <code>MegaMoEBalancedExperts.forward()</code> delegates non-training or no-grad calls (eval, pipeline warmup, and activation-recomputation forward pass 1) directly to staged <code>super().forward()</code>, clears <code>w1.grad_added_to_main_grad</code> / <code>w2.grad_added_to_main_grad</code> (so recompute pass 1 does not suppress backward <code>dW</code> accumulation on replay), and offsets MTP layers by <code>self.config.num_layers</code>. Because precision-aware optimizers update BF16 weights without bumping PyTorch <code>w._version</code>, <code>patch_mega_moe_weight_generation</code> wraps <code>train_step</code> to invoke <code>advance_weight_generation()</code> after <code>optimizer.step()</code>, wraps <code>forward_backward_func</code> to invoke <code>restart_balance_counts()</code> before each pass (<code>check_grads_gathered()</code> on replay), and resets/gathers stranded warmup state via <code>_gather_balance_grads(layers=[layer])</code>.
3. <b>Last-microbatch gather and gfx1250 CU LDS deadlock avoidance</b>: <code>InKernelBalance.next_forward()</code> sets <code>gather=True</code> exclusively on the final microbatch (<code>next_microbatch == get_num_microbatches() - 1</code>), accumulating lent-slot gradients locally across earlier microbatches before returning complete owner <code>dW</code> ahead of DDP hooks. To prevent cross-rank/stream queue deadlocks (<code>GPU_MAX_HW_QUEUES=2</code>) when an <code>85,472 B</code> RCCL reduce-scatter overlaps a <code>278,528 B</code> MegaMoE backward kernel on MI455X's <code>327,680 B</code> CU LDS (<code>turbo_mega_moe_ordered_grad_reduce</code>, default on for <code>gfx1250</code>), <code>patch_mega_moe_grad_reduce_order</code> drains issued DDP collectives (<code>finish_issued_grad_reduce</code>) inside <code>before_backward_stage()</code>.

## Impact & evaluation boundaries

- <b>4× AMD Instinct MI455X (</b><b><code>gfx1250</code></b><b>, </b><b><code>EP=4</code></b><b>, </b><b><code>TP=1</code></b><b>, </b><b><code>BF16</code></b><b>, 4-layer DeepSeek-V3 proxy with synthetic routing, PR </b><b><code>#1722</code></b><b>)</b>:
  - <b>Skewed routing (</b><b><code>router bias std=1.0</code></b><b>)</b>: <b>+10.22% tokens/s/GPU</b> over unbalanced BF16 MegaMoE.
  - <b>Uniform routing (</b><b><code>std=0</code></b><b>)</b>: <b>−2.43% tokens/s/GPU</b> (weight-lending plan + slot copy/gather overhead when load is already even).
  - <b>Balance off parity</b>: Step time within <b>0.16%</b> of baseline with matching training loss curves.
- <b>4× MI455X Muse Spark 816B-A42B 4-layer EP4 proxy (</b><b><code>mi455x_v11</code></b><b>, </b><b><code>BF16</code></b><b>, </b><b><code>GBS=48</code></b><b>, mean over iterations 3–30, PR </b><b><code>#1801</code></b><b>)</b>:
  - <b>Full </b><b><code>mi455x_v11</code></b><b> stack</b>: MegaMoE step time improves <code>1.000 → 0.914</code> (<b>+9.4% tokens/s/GPU</b>) and DeepEP improves <code>1.000 → 0.902</code> (<b>+10.9% tokens/s/GPU</b>), alongside companion PRs <code>#1775</code> (fused Adam + grad clip: <b>−10%</b> optimizer GPU time) and <code>#1776</code> (post-expert norm tuning: <b>−41%</b> kernel time).
- <b>Validation guards & undisclosed boundaries</b>: <code>validate_turbo_mega_moe_balance</code> (<code>rocm_arg_validation.py</code>) restricts activation to <code>gfx1250</code> only, <code>use_turbo_mega_moe=True</code>, <code>bf16=True</code>, <code>turbo_mega_moe_precision=bf16</code>, <code>add_bias_linear=False</code>, <code>1 < EP <= 8</code>, <code>TP=1</code>, and rejects <code>deepseek_v4</code>, CUDA graphs, <code>delay_wgrad_compute</code>, <code>patch_zero_bubble</code>, <code>patch_primus_pipeline</code>, <code>enable_odc_lb_mini</code>, and <code>moe_replica</code> (<code>#1508</code>). Internal <code>Primus-Turbo#959</code> C++/FlyDSL kernel implementation (<code>fused_mega_moe</code>, <code>balance_heap</code>) and long-run multi-node convergence curves are not disclosed in <code>AMD-AGI/Primus#1801</code>.

## Public resources

- Primary PR: [AMD-AGI/Primus#1801 — Sync code from dev to main for mi455x\_v11](https://github.com/AMD-AGI/Primus/pull/1801) (commit <code>17f730d</code>, merged 2026-12-29; brings <code>#1722</code> <code>turbo_mega_moe_balance</code>)
- Companion kernel reference: <code>AMD-AGI/Primus-Turbo#959</code> (internal kernel dependency referenced by <code>#1722</code>/<code>#1801</code>)
- Implementation: <code>primus/backends/megatron/core/extensions/mega_moe.py</code> (<code>MegaMoEBalancedExperts</code>, <code>InKernelBalance</code>), <code>primus/backends/megatron/patches/turbo/mega_moe_patches.py</code>, <code>primus/configs/modules/megatron/primus_turbo.yaml</code>, <code>primus/backends/megatron/patches/args/rocm_arg_validation.py</code>

## Relationship to existing entries

- Serves as the fused-kernel counterpart to <mention url="https://app.notion.com/p/44695647fb2a8174baedec75163f0536">Dynamic MoE expert replication for Turbo DeepEP & alltoall (Primus)</mention> (<code>#1508</code>, which <code>validate_turbo_mega_moe_balance</code> explicitly rejects when MegaMoE is enabled) and complements token-level routing deduplication/placement in <mention url="https://app.notion.com/p/44095647fb2a81f9a60aec644b2d8d80">Token-dedup MoE All-to-All & co-activation KL expert placement (Primus)</mention>.
- Directly extends <mention url="https://app.notion.com/p/77562a16a085453aa50e5744e3382f7e">Mega MoE fused MegaKernel</mention> by resolving expert skew inside <code>fused_mega_moe</code> and fixes cache invalidation alongside <mention url="https://app.notion.com/p/893ccbb87b354e7e8fedbc0a18ca7117">Precision-aware optimizer (BF16/FP8 optimizer states)</mention> (where weight updates do not increment <code>w._version</code>).

## Research follow-ups

- [ ] Inspect <code>Primus-Turbo#959</code> once public to verify the FlyDSL <code>balance_heap</code> greedy assignment cost model and slot-buffer memory footprint on MI455X.
- [ ] Profile adaptive threshold tuning (<code>min_gain_permille</code>) or dynamic enable/disable per layer to eliminate the −2.43% uniform-routing regression.
- [ ] Evaluate whether CUDA graph capture or FP8 MegaMoE precision can be supported alongside step-scoped <code>InKernelBalance</code> lifecycle tracking.

## Papers & slides

- GitHub deck folder: [2027-01-01-primus-mega-moe-in-kernel-balance](https://github.com/wang-zerui/pretraining-landscape-decks/tree/main/decks/infra/2027-01-01-primus-mega-moe-in-kernel-balance)
- Companion deck (<code>.pptx</code> and <code>.pdf</code>):

<file source="notion-file-block://44895647-fb2a-8186-80c8-cb5186f3ab08/362add8c-5d34-4403-af4f-2cc5abd40060?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=2027-01-01-primus-mega-moe-in-kernel-balance.pptx" />

<pdf source="notion-file-block://44895647-fb2a-81ec-95bf-f97d3ea9945a/42e90fd6-c23d-4860-83a5-5657ddc9d725?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=2027-01-01-primus-mega-moe-in-kernel-balance.pdf" />

### Slide architecture & mechanism figures

<image source="notion-file-block://44895647-fb2a-81e7-aaec-e43be417abb9/18bf3934-a70f-47f9-8f89-ba923c14d44d?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=m1_01_hook.svg">
Fused MegaMoE Skew Hook: Hot E0 Overload vs. Idle Peer Ranks
</image>

<image source="notion-file-block://44895647-fb2a-8106-a770-d6e390169f4f/7ddbee3e-c7b2-4012-b999-93dbd1df08ce?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=m1_02_bg_toy.svg">
Running Toy: 4 EP Ranks on MI455X (E0..E7, slots=4)
</image>

<image source="notion-file-block://44895647-fb2a-8194-96dc-ffeeb6c1607c/155a0f36-40e8-47d0-b88f-702d1c3c88c3?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=m1_03_bg_baseline.svg">
Staged Dispatcher Path vs. Zero-Dispatcher Fused MegaMoE
</image>

<image source="notion-file-block://44895647-fb2a-81fd-9b68-d3acf6ce3dc1/08b1dd51-7a63-46ef-8912-5498fb88e022?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=m1_04_suitor_external.svg">
Suitor 1: External Replica Router (#1508) Rejected at Startup
</image>

<image source="notion-file-block://44895647-fb2a-81fa-8e85-d7fb2b2554e1/9d7b9cf4-2b94-45e3-a2c2-798bb90b1991?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=m1_05_suitor_naive.svg">
Suitor 2: Naive Per-Forward Lending Breaks Under Recompute and Precision Optimizers
</image>

<image source="notion-file-block://44895647-fb2a-8114-ae75-e76ed6128c7f/861afeb5-faa0-4a07-b035-0d46a67d1a07?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=m1_06_villain.svg">
Structural Culprit: Opaque Kernel, Uncounted Passes, and LDS Contention
</image>

<image source="notion-file-block://44895647-fb2a-8199-be1d-d601fcc2b058/a1715fe0-4d86-4d01-80a7-e6cd1d7c3b65?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=m1_07_dark_dilemma.svg">
Design Dilemma: Lose Kernel Fusion vs. Stall on Skewed Experts
</image>

<image source="notion-file-block://44895647-fb2a-8123-af22-c8c61b26c26c/95c9ec83-4fca-4b8f-ad45-cf769ce2ae40?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=m1_chart_obs.png">
Measured Observation: 4x MI455X DeepSeek-V3 Proxy Throughput Under Skew vs. Parity
</image>

<image source="notion-file-block://44895647-fb2a-81e2-811f-eea11ca9ab8e/13679572-6da6-43ad-83a5-6c11a3e3b977?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=m1_08_insight.svg">
Insight: Step-Scoped In-Kernel Expert Lending With Last-Microbatch Gather
</image>

<image source="notion-file-block://44895647-fb2a-81b4-81c3-fb04f70d9ea3/cffecee2-2c76-43a2-8ccb-a239ac3636e9?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=m1_09_overview.svg">
Primus Step-Scoped In-Kernel Lending System Overview
</image>

<image source="notion-file-block://44895647-fb2a-8194-80c0-fce78a4f2dd0/8c02fb4a-625f-420e-9d6c-43f59f6c01bd?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=m1_10a_q1_problem.svg">
Quest 1 Problem: Rigid Fused Launch vs. Wasteful Re-Planning
</image>

<image source="notion-file-block://44895647-fb2a-816b-995e-fa0a8e0b2aeb/0847dedc-169f-43ed-b133-010d03d5eed9?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=m1_10_q1_mech.svg">
Quest 1 Mechanism: InKernelBalance Lends Hot Experts Inside One Launch
</image>

<image source="notion-file-block://44895647-fb2a-8185-b0a6-e589d87f798d/88cd0a01-8e15-4e2c-a279-7db68974d052?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=m1_11a_q2_problem.svg">
Quest 2 Problem: Recompute, Warmup/Eval, and Versionless Optimizers
</image>

<image source="notion-file-block://44895647-fb2a-816b-ba23-e6203d674057/e33fcc98-3d6f-4fd5-9b63-fe84da4dda78?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=m1_11_q2_mech.svg">
Quest 2 Mechanism: Grad-Gated Forward Dispatch and Step-Tied Weight Generations
</image>

<image source="notion-file-block://44895647-fb2a-8159-80dc-d5b1182cf1f6/51fb7bdd-3c91-48cc-a07f-2220af049b5a?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=m1_12a_q3_problem.svg">
Quest 3 Problem: gfx1250 CU LDS Deadlock (278 KB + 85 KB > 328 KB) and Unordered Gather
</image>

<image source="notion-file-block://44895647-fb2a-8106-b541-e013b47ba3ac/439cc45e-2d83-4174-b563-44757fed4ff8?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=m1_12_q3_mech.svg">
Quest 3 Mechanism: Early Reduce-Scatter Drain and Last-Microbatch Slot Gather
</image>

<image source="notion-file-block://44895647-fb2a-81e5-a800-cbd83633bf6b/bd2cdbeb-2b3c-4661-ad6a-f95f138a9e1b?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=m1_13_together.svg">
End-to-End 2-Microbatch Step Timeline Across Rank 0, Rank 1, and Weight Generation
</image>

<image source="notion-file-block://44895647-fb2a-81d1-8bf0-d412c9012ac6/e876f7f2-1c02-45df-9bb2-f03dd214c444?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=m1_chart_eval.png">
Evaluation Results: +10.22% Skewed DS-V3 Throughput and Muse Spark mi455x\_v11 Stack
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
