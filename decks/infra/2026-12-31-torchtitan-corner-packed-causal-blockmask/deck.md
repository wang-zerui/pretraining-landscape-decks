---
title: "Corner-Based Block Classification for Packed Causal FlexAttention"
authors: "Pretraining Infra Survey (Source: PyTorch TorchTitan PR #6930)"
affiliations: "TorchTitan · FlexInnerAttention · NVIDIA H20 & A800"
venue: "Industrial Pretraining Infra Landscape (2026)"
url: "github.com/pytorch/torchtitan/pull/6930"
theme: light
font: FreeSans
accent: "#1F4E79"
problem: "#C00000"
good: "#2E7D32"
page_numbers: true
minutes: 12
---

<!-- story:
plot: P1 indictment (full B^2 block sweep is overly strict) + P2 unnoticed fact (monotone lower bound reduces classification to 4 corners)
mcguffin: "4-corner block reduction"
villain: blind pairwise block-mask sweep evaluates all B^2 (16,384) token pairs per block even though packed causal visibility has a nondecreasing row lower bound
bar: build exact global and sliding-window FlexAttention BlockMasks for 32K-196K packed batches without stalling training steps
pain: 58.97 ms per step to build sliding + global BlockMasks at 131,072 tokens on NVIDIA H20 (31.54 ms sliding + 27.90 ms global)
suitors: exhaustive 128x128 pair sweep (dies: 58.97 ms at 131K tokens and 16,384 checks per block), skip separate_full_blocks / coarse mask (dies: loses full-block fast path or breaks exactness)
dark: exact BlockMask needs 16,384 checks/block (58.97 ms at 131K), while skipping block classification breaks full-block kernel fast paths or bitwise parity -> impossible?
turn: every packed causal row sees contiguous [lower(q), q] with nondecreasing lower(q), so 4 corners classify any aligned square block identically (H20 classification kernel drops 1.797 -> 0.004 ms; isolated mask build -59.75% at 131K)
tags: ❶ Prove 4-corner monotonicity for packed causal + SWA  ❷ Shrink sequence via corner_token to BLOCK_SIZE=2  ❸ Lift grid + dQ schedule into real BlockMask with fallbacks
release: 23.74 ms mask build at 131K on H20 (-59.75%), -3.92% preloaded step time on H20, -18.95% on A800 at 131K preloaded, bitwise-identical weights & grads
url: https://github.com/pytorch/torchtitan/pull/6930
-->

# Packed FlexAttention checks 16,384 pairs for every single block
%% beat: hook
![BlockMask sweeps 16,384 token pairs per 128x128 block every step](figures/d2_01_hook.png){right 55%}
- Packed batches rebuild `BlockMask` every step from `positions`
- Hybrid models invoke it twice: **global** and **sliding-window**
- !!16,384 predicate checks!! run per `128x128` block

# Mask construction burns 58.97 ms per step at 131K tokens
%% beat: stakes
%% big: 58.97 ms
%% sub: isolated sliding + global BlockMask build at 131,072 tokens on NVIDIA H20 (31.54 ms + 27.90 ms)
%% source: pytorch/torchtitan PR #6930 (Muse Glimmer debug, packed C4, ctx 4,096, PyTorch 2.15 + Triton 3.9)

# Running example: sixteen packed tokens across two documents
%% beat: background
![Toy: 16 packed tokens across Doc 0 and Doc 1 on a 4x4 grid of B=4 blocks](figures/d2_02_bg_toy.png){full}
<!-- notes: 这是全篇沿用的运行示例：一条长度为 16 的拼接训练序列，包含文档 Doc 0（位置 0 到 6）与 Doc 1（位置 7 到 15），按块大小 B=4 划成 4x4 个块。其中蓝色 Full 块（如 Q[12..15] 对 K[8..11]）内全部 16 个 token 对均可见，可走无掩码快路径；黄色 Partial 块跨越文档边界或对角线，需逐点算掩码；灰色 Empty 块完全不可见直接跳过。生产环境中 B=128，每块多达 16384 个点对。 -->

# Baseline TorchTitan sweeps full B-by-B blocks twice per step
%% beat: background
![Baseline pipeline: positions -> and_masks -> create_block_mask(BLOCK_SIZE=128) -> BlockMask](figures/d2_03_bg_baseline.png){full}
<!-- notes: 看基线代码在 TorchTitan 中的调用路径。每收到一个微批次的 positions 张量（遇到新文档归零），FlexInnerAttention 与 SlidingWindowFlexInnerAttention 各自把因果掩码、高效文档边界掩码 get_efficient_causal_mask_mod_for_packed_document 以及可选滑动窗口组合成 mask_mod，再交给编译后的 create_attention_mask(..., BLOCK_SIZE=128)。内核被迫在每个候选块上遍历全部 128x128 像素来输出稀疏索引与反向 dQ 写入序。 -->

# Suitor 1: exhaustive 128x128 sweep stalls at 131K tokens
%% beat: suitor
![Suitor 1: exhaustive 128x128 sweep checks all 16,384 pairs per block](figures/d2_04_suitor_full_sweep.png){right 55%}
- Evaluates `mask_mod(b, h, q, kv)` on every `(q, kv)` pair
- Reads `doc_start[q]` `16,384x` even inside solid Full/Empty blocks
- !!58.97 ms!! at `131,072` tokens on H20 (`31.54 + 27.90 ms`)
<!-- notes: 第一个基线方案就是当前的逐对全扫描：哪怕整块全空或整块全满，内核也必须把 128x128 共 16384 个坐标全部送进 mask_mod 计算并读取 doc_start[q]。在 NVIDIA H20 上实测，当序列扩展到 131072 token 时，单次同时构造滑动窗口和全局掩码就要消耗 58.97 毫秒。 -->

# Suitor 2: skipping full-block separation slows FlashAttention kernels
%% beat: suitor
![Suitor 2: skipping separate_full_blocks forces masked loops onto full interior blocks](figures/d2_05_suitor_no_sep.png){right 55%}
- Disabling `separate_full_blocks` merges Full blocks into Partial
- Forces `mask_mod` evaluation inside the FlashAttention loop
- !!Loses full-block fast path!! and still checks emptiness
<!-- notes: 第二个思路是干脆省掉“满块与半满块分离”的判定，或者用粗糙块掩码替代。但这样一来，像示例中 Q[12..15] 对 K[8..11] 这种内部满块会被降级成 Partial 块，迫使底层 FlashAttention 在内层循环里继续执行逐元素掩码判断，白白损失满块快路径；而且判断块是否全空依然躲不开扫描开销。 -->

# Villain: blind B-by-B sweep ignores row monotonicity
%% beat: villain
![Villain: create_block_mask treats packed causal mask as an arbitrary black-box predicate](figures/d2_06_villain.png){full}
> Neither `BlockMask` nor FlashAttention is broken: ==blind pairwise sweeping== ignores monotone row intervals
<!-- notes: 问题的结构性反派既不是 FlexAttention 内核也不是 BlockMask 数据结构，而是“把结构化掩码当成任意黑盒”的盲目扫描方式。create_block_mask 假定掩码内部可能藏着任意离散空洞，只能做 O(B^2) 穷举；但实际上，拼接因果掩码与滑动窗口中每一行可见的键永远是连续区间 [lower(q), q]，且下界 lower(q) 随查询位置单调不减，绝对不可能在块内部突然挖出一个洞。 -->

# Exact B-by-B sweeps stall while coarse masks break fast paths
%% beat: dark
![Dark moment: (a) exact 128x128 sweep costs 58.97 ms vs (b) coarse mask loses full-block fast path](figures/d2_07_dark_dilemma.png){full}
<!-- notes: 这造成了看似无解的困局。左侧路线 a 坚持逐对精确扫描，能够保住 Full/Partial/Empty 三分类与分块调度，但在长序列下要付出 16384 次/块的计算代价；右侧路线 b 试图简化分类逻辑，却又立刻丢掉满块快路径或破坏与原掩码的逐位一致性。 -->

# Fact: corner grid cuts classification GPU time by 99.8%
%% beat: observation
![H20 observation: classification kernels drop 1.797 -> 0.004 ms and 131K build drops -59.75%](figures/d2_chart_obs_h20.png){full}
<!-- notes: H20 上的 Profiler 实测揭示了惊人的空间：看左图，在 32K 序列下原版两个分类内核耗时 1.797 毫秒，换成四角网格后直接坍缩到 0.004 毫秒（降幅 99.8%），全部掩码相关内核从 7.622 ms 降至 5.829 ms。看右图，131K 序列的孤立掩码构造耗时从 58.965 ms 骤降至 23.735 ms（-59.75%），证明分类步骤正是长上下文掩码构建的核心瓶颈。 -->

# Insight: four corners uniquely classify any aligned square block
%% beat: insight
![Before: 4x4 grid tests every (q, kv) vs Ours: 2x2 corners A and B classify identically](figures/d2_08_insight.png){full}
> ==4-corner block reduction== turns every `B x B` block into a `2 x 2` check with an identical `BlockMask`
<!-- notes: 核心洞察一目了然：左侧传统方法要在一个 B x B 块内逐个扫描全部 B^2 个位置；右侧利用可见区间下界的单调性，只需保留每个块首尾两行两列的 4 个角点（特别是右上角 A 和左下角 B），就能在 O(1) 时间内给出与全块扫描一模一样的 Empty / Full / Partial 判定结果。 -->

# Three challenges to realize 4-corner BlockMasks in TorchTitan
%% beat: challenges
- ❶ Guarantee exact equivalence across boundaries, diagonals, and SWA → ==Monotone Corner Proof==
- ❷ Reuse compiled `create_attention_mask` without custom Triton code → ==2x2 Corner Shrinkage==
- ❸ Lift `2x2` outputs to `(B, B)` with valid `dQ` schedules → ==Direct BlockMask Lift==
<!-- notes: 将这个几何性质安全落入 TorchTitan 生产代码，需要解决三个具体挑战：第一，必须严格证明在文档起始前空区间、对角线块以及叠加滑动窗口后，四角判定依然与逐点扫描完全等价；第二，不能另起炉灶手写难维护的 Triton 掩码算子，要直接借力 PyTorch 编译好的 create_attention_mask；第三，需要把缩放后 2x2 网格产生的索引和 dQ 写入序无损还原成真实长度的 BlockMask，并妥善兜底非方阵块等边界形状。 -->

# _packed_causal_block_mask integrates three stages cleanly
%% beat: overview
![Overview: _packed_causal_block_mask runs (1) Corner Proof -> (2) 2x2 Shrinkage -> (3) BlockMask Lift](figures/d2_09_overview.png){full}
<!-- notes: 这是 TorchTitan attention.py 中新增 _packed_causal_block_mask 的三段式总览图。无论是全局因果注意力还是滑动窗口注意力，都统一进入该函数：步骤一利用单调下界几何性质判定是否适用方阵角点；步骤二通过 corner_token 映射把序列压缩到 2*(L/B) 长度并以 BLOCK_SIZE=2 调用原编译构建器；步骤三将角点网格元数据直接注入公开 BlockMask 构造函数，并保留矩形/尾块回退保护。 -->

# ❶ Arbitrary masks hide holes; packed causal bounds never decrease
%% beat: quest
![Quest 1 problem: non-monotone masks hide center patterns while boundary and SWA shift lower bounds](figures/d2_10a_q1_problem.png){full}
<!-- notes: 先看挑战一为何不能盲目套用角点。如果是一个任意黑盒掩码，即使四个角全亮或全暗，中间依然可能藏着相反的值；此外在拼接因果序列中，首个文档之前的 token 对全行都不可见、对角块混有自注意力与未来屏蔽、滑动窗口还会把可见左边界向右推移，这些边界都必须纳入严格证明。 -->

# ❶ Top-right A and bottom-left B decide Empty, Full, or Partial
%% beat: mechanism
![Quest 1 step 1: below diagonal, if top-right corner A is masked then whole block is Empty](figures/d2_10_q1_mech_s1.png){full}
--
![Quest 1 step 2: if bottom-left corner B is visible then lower(q_last)<=kv0 so block is Full](figures/d2_10_q1_mech_s2.png){full}
--
![Quest 1 step 3: diagonal blocks and mixed corners map cleanly to Partial](figures/d2_10_q1_mech_s3.png){full}
<!-- notes: 来看挑战一的严格三步判定。第一步，在主对角线下方，所有键都在查询之前；若最靠上、最靠右的角点 A（q_first, kv_last）都被屏蔽，由于 lower(q) 单调不减，下方行看到更右的起点且左边的键更早，整块必然全空（Empty）。第二步，若最左下角 B（q_last, kv_first）可见，说明连最后一行都能看到最老的键，上方所有行下界更靠左、右侧所有键更靠近查询，整块必然全满（Full）。第三步，其余情况及有效对角块（A 未来被遮、B 至少看见自己）均精确落入 Partial，而在首文档前全空的对角块则 A、B 皆隐并被正确判为 Empty。 -->

# ❷ Naive subsampling loses corners and custom kernels duplicate dQ
%% beat: quest
![Quest 2 problem: full builder sweeps B^2 pairs while 1-point striding misses Full vs Partial](figures/d2_11a_q2_problem.png){full}
<!-- notes: 进入挑战二：如何在不重写整套稀疏块表和反向梯度 dQ 写顺序核函数的前提下触发四角计算？如果只对每个块采一个代表点，无法同时表达 A 和 B 两个对角角点，也就无法区分 Full 与 Partial；而自己另写 Triton 扫描器则会丢失与 PyTorch BlockMask 内部 dQ_write_order 的兼容性。 -->

# ❷ corner_token shrinks sequence to 2x2 per block at BLOCK_SIZE=2
%% beat: mechanism
![Quest 2 step 1: original 16-token axis partitioned into four B=4 blocks](figures/d2_11_q2_mech_s1.png){full}
--
![Quest 2 step 2: corner_token maps indices to 0,3, 4,7, 8,11, 12,15 with corner_len=8](figures/d2_11_q2_mech_s2.png){full}
--
![Quest 2 step 3: create_attention_mask runs at BLOCK_SIZE=2 keeping the exact 4x4 block grid](figures/d2_11_q2_mech_s3.png){full}
<!-- notes: 动画展示极其巧妙的 index 映射技巧。第一步，原序列有 16 个 token，每 B=4 个划为一块。第二步，定义映射 corner_token(i) = (i // 2) * q_size + (i % 2) * (q_size - 1)，把第 j 块映射成仅含首尾两个角点 (0, 3), (4, 7), (8, 11), (12, 15) 的新轴，长度变为 corner_len = 2 * (L / B) = 8。第三步，用 corner_mask_mod 直接以 BLOCK_SIZE=2 调用原编译函数 create_attention_mask；由于块数量仍是 4x4，PyTorch 会按 2x2 块精准算出全部稀疏索引和反向 dQ 调度，B=128 时每块计算量从 16384 骤降为 4（4096 倍缩减）。 -->

# ❸ Raw corner output has wrong dimensions; rect tiles need fallback
%% beat: quest
![Quest 3 problem: corner_block_mask reports wrong seq_lengths/BLOCK_SIZE and unsafe shapes break corners](figures/d2_12a_q3_problem.png){full}
<!-- notes: 最后看挑战三的工程收口。create_attention_mask 返回的 corner_block_mask 虽然算对了块索引表，但它记录的序列长度是缩水后的 2*(L/B)，BLOCK_SIZE 也是 (2, 2)，掩码函数是 corner_mask_mod。如果直接修改字段或事后覆盖，还会触发 KV 布局二次转置；同时遇到 flex_flash 的 256x128 矩形分块或未对齐尾块时，角点映射不再成立。 -->

# ❸ Construct real BlockMask directly and guard non-square shapes
%% beat: mechanism
![Quest 3 step 1: pass corner indices and dQ schedule into public BlockMask constructor](figures/d2_12_q3_mech_s1.png){full}
--
![Quest 3 step 2: fall back cleanly for rectangular tiles, width <= 2, or unaligned tails](figures/d2_12_q3_mech_s2.png){full}
<!-- notes: 解决方案分两步实现。第一步，不改旧对象，而是直接把 corner_block_mask 算出的 kv_indices、full_*、q_indices 和全部 dq_* 调度表原封不动传给公开构造函数 BlockMask(...)，同时填回真实的 seq_lengths=(L, L)、BLOCK_SIZE=(q_size, kv_size) 与原始 mask_mod（Partial 块内依然用真掩码逐点计算），彻底消除二次转置。第二步，在入口处设置严格守卫：仅当 q_size == kv_size > 2 且 seq_len % q_size == 0 时走角点快路径，否则（如 256x128 矩形 tile 或上下文并行重排后）安全回退原路径。 -->

# Putting it together: end-to-end 16-token corner BlockMask flow
%% beat: together
![Putting it together: 16 tokens -> corner_token len 8 -> BLOCK_SIZE=2 -> real BlockMask -> flex_attention](figures/d2_13_together.png){full}
<!-- notes: 串联全流程：16 个拼接序列 token 先经角点映射压缩为 8 个边界索引，由 BLOCK_SIZE=2 的编译构造器在毫秒级产出 4x4 块索引与 dQ 写入序，再无损封装为 B=4 的真实 BlockMask 驱动 flex_attention 前向与反向。全程零额外图编译、零图断裂，输出与暴力全扫描完全逐位一致。 -->

# Evaluation setup on NVIDIA H20 and A800
%% beat: eval_setup
- **Hardware**: `1x H20`, `1x A800` (`PyTorch 2.15`, `Triton 3.9`), `8L` decoder
- **Workload**: Muse Glimmer (`FlexAttention`), packed C4 (`ctx=4096`), `32K-196K`
- **Questions**:
  - Q1: Isolated build & kernel speedup on H20? (❶❷)
  - Q2: Preloaded vs. Normal step time? (❷❸)
  - Q3: Bitwise parity & fallback limits? (❶❸)
<!-- notes: 来看 PR #6930 在 NVIDIA H20 与 A800 上的详实评测。工作负载采用 Muse Glimmer 调试配置、FlexAttention 与 4096 上下文拼接 C4 数据，覆盖 32K 到 196K token 长度，并单独补充了 8 层合成解码器验证，从孤立构图、端到端步长和逐位等价性三个维度全面检验。 -->

# ❶❷ Cuts 131K mask build by 59.75% on H20 (61.9% sliding)
%% beat: result
![Isolated 131K mask build on H20: Sliding -61.9%, Global -56.9%, Both -59.75%](figures/d2_chart_isolated_131k.png){right 55%}
- `131K` Both masks: `58.965 -> 23.735 ms` (**-59.75%**)
- `131K` Sliding: `31.539 -> 12.019 ms` (**-61.9%**); Global: `27.900 -> 12.019 ms`
- `32K` Both masks: `8.001 -> 6.192 ms` (**-22.61%**)
> Takeaway: Corner grid cuts 131K mask construction by 35.2 ms per step.
<!-- notes: 先看 H20 孤立构图实测（GPU 上预置 positions，预热 24 次取 100 次中位值）。在 131072 token 规模下，滑动窗口掩码耗时从 31.539 ms 降至 12.019 ms（-61.9%），全局因果掩码从 27.900 ms 降至 12.019 ms（-56.9%），联合调用从 58.965 ms 降至 23.735 ms（净省 35.2 ms，降幅 59.75%）；32K 规模也下降了 22.61%。 -->

# ❷❸ Preloaded steps drop 3.92% (H20) and 18.95% (A800 131K)
%% beat: result
![Preloaded C4 and Normal-loading step times across H20 and A800](figures/d2_chart_e2e_step.png){full}
> Takeaway: Preloaded steps improve reliably (-3.76% to -18.95%); normal loading shows A800 variance.
<!-- notes: 再看端到端 Trainer 实测（诚实呈现全貌）。左图是剥离数据加载抖动后的 Preloaded C4 表现：H20 32K 下 ABBA 与 BAAB 均稳定提速 3.92%（45.74 降至 43.95 ms），A800 32K 提速 3.76%，131K 提速 18.95%（197.94 降至 160.44 ms）；另在 8 层解码器上 131K 降 3.15%、196K 降 6.52%。右图则是 Normal-loading 实测：H20 中位耗时仍降 3.8%（但全窗均值 +0.54%），而 A800 出现 +3.98% 至 +13.38% 的未解波动，PR 明确标注该数据加载回归原因尚未查明。 -->

# ❶❸ Bitwise parity verified; open limits and fallbacks
%% beat: limits
- **Bitwise**: H20 `304`-step hashes & `8L` `10`-step weights/grads match **0 diff**; `65` CPU tests pass
- **Gaps**: Normal-loading A800 variance (`+3.98%..+13.38%`) unexplained; no distributed Trainer run; `flex_flash` bwd unverified
- **Limits**: Square aligned blocks (`q_size==kv_size>2`, `L % B==0`); post-CP rebuild unchanged
<!-- notes: 来看正确性与评测边界。正确性方面，65 项 CPU 单元测试（含 PyTorch 2.17 dev）全过，H20 304 步端到端最终参数与梯度哈希、8 层合成解码器 10 步权重/梯度均实现逐位零误差一致。边界方面则需明确：Normal-loading 在 A800 上的回归原因尚未定位、目前尚无多卡分布式 Trainer 实测、FLASH 反向尚未验证、且矩形分块（如 256x128）与未对齐尾块仍回退原构图器。 -->

# Summary
%% beat: summary
- **Pain -> Insight**: `128x128` sweep takes **58.97 ms** (`131K`); monotone bounds reduce blocks to **4 corners**
- **❶ Proof**: `A` + `B` corners match Empty / Full / Partial
- **❷ Shrinkage**: `corner_token` + `BLOCK_SIZE=2` cuts kernel **99.8%** (`1.797 -> 0.004 ms`)
- **❸ Lift**: **-59.75%** `131K` build, **-3.92%** H20 / **-18.95%** A800 step
%% qr: https://github.com/pytorch/torchtitan/pull/6930
<!-- notes: 总结全篇：针对 TorchTitan 拼接因果 FlexAttention 每步逐对扫描 16384 个坐标导致 131K 序列构图高达 58.97 毫秒的瓶颈，PR #6930 利用可见下界单调性提出四角归约。通过 corner_token 将序列压缩为 BLOCK_SIZE=2 网格并直接构造真实 BlockMask，使 H20 分类内核耗时降幅达 99.8%，131K 构图加速 59.75%，Preloaded 端到端单步提速 3.92%（H20）至 18.95%（A800 131K）并保持逐位一致。 -->
