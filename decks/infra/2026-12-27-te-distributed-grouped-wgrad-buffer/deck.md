---
title: "Direct grad_buffer() Write for Distributed-Weight Grouped Wgrads"
authors: "Pretraining Infra Survey (Source: NVIDIA TransformerEngine PR #4101)"
affiliations: "NVIDIA TransformerEngine · GroupedLinear · GroupedMLP · MoonEP"
venue: "Industrial Pretraining Infra Landscape (2026)"
url: "github.com/NVIDIA/TransformerEngine/pull/4101"
theme: light
font: FreeSans
accent: "#1F4E79"
problem: "#C00000"
good: "#2E7D32"
page_numbers: true
minutes: 12
---

<!-- story:
plot: P1 conventional wisdom indicted (+ P5 root-cause: treating DistributedWeight as incompatible with fused main_grad buffer dispatch)
mcguffin: "direct grad_buffer() wgrad dispatch"
villain: blanket not is_dist_weight guard in GroupedLinear and GroupedMLP forcing scratch allocation and finalize_group_grads D2D copy
bar: zero extra HBM overhead and bit-consistent gradients across single_grouped_weight and per-expert grouped MoE layers on 64x GB300 NVFP4
pain: 79.10 GiB/iter D2D traffic and 5.02 ms/iter exposed D2D stalls on 64x GB300 NVFP4 82-layer MoonEP (~67 GiB/iter from expert wgrads)
suitors: scratch + finalize_group_grads D2D copy (dies: allocates scratch + copies ~67 GiB/iter, totaling 79.10 GiB/iter and 5.02 ms/iter exposed D2D), unconditional main_grad/grad_buffer reuse (dies: sharded main_grad shape mismatches, crashes leader-only E_leader groups, and accumulate=True corrupts recycled buffers)
dark: distributed weights shard main_grad across ranks so GEMM cannot accumulate directly into main_grad, yet scratch + copy wastes ~67 GiB/iter D2D
turn: ~67 of 79.10 GiB/iter (84.6% derived) is purely redundant expert-wgrad copying into a pre-existing recycled grad_buffer() reduce-scatter send buffer (measured on 64x GB300 in PR #4101)
tags: ❶ Validate group grad_buffer() & safe fallback  ❷ Overwrite recycled grad_buffer() directly  ❸ Unify GroupedLinear & GroupedMLP backward
release: D2D volume 79.10 -> 12.19 GiB/iter (~67 GiB/iter saved), exposed D2D 5.02 -> 0.91 ms/iter, steady-state p50 step ~23 ms faster (~1.0% throughput), 0 extra HBM
url: https://github.com/NVIDIA/TransformerEngine/pull/4101
-->

# Distributed MoE weights shard optimizer gradients across ranks
%% beat: hook
![DistributedWeight in 82-layer MoE: unsharded wgrad GEMM reduces into sharded main_grad](figures/d1_01_hook.png){right 55%}
- `MoonEP` and Megatron `GTP` shard `main_grad`
- Expert GEMMs still compute full `[E, Out, In]` wgrads
- `finalize_group_grads` reduce-scatters into shards

# Scratch copies waste 79.10 GiB/iter D2D on 64x GB300
%% beat: stakes
%% big: 79.10 GiB/iter
%% sub: total D2D traffic (5.02 ms/iter exposed D2D on 64x GB300 NVFP4 82-layer MoonEP)
%% source: NVIDIA/TransformerEngine PR #4101 (nsys + ntrace, 250-iter full-iteration CUDA graph)

# Three expert weight patterns span 82 MoE layers
%% beat: background
![Running example: E_single packed weight, E_list per-expert list, E_leader partial group](figures/d1_02_bg_toy.png){full}
<!-- notes: 全篇围绕这三类 MoE 分布式权重展开演示。左侧 E_single 是单张量打包模式，weights 只有一个形状为 [E, Out, In] 的参数，提供 grad_buffer()；中间 E_list 是逐专家列表模式，每个专家参数 Wi 都提供各自的 reduce-scatter 发送缓冲区；右侧 E_leader 是仅领队绑定缓冲区的历史兼容模式，只有 W0 提供 grad_buffer()，其余跟随参数没有，必须安全回退。 -->

# Distributed wgrads flow through a four-stage lifecycle
%% beat: background
![Lifecycle: Grouped GEMM -> grad_buffer() -> finalize_group_grads -> sharded main_grad](figures/d1_03_bg_lifecycle.png){full}
> Every `DistributedWeight` already owns a transient `grad_buffer()` for `ReduceScatter`
<!-- notes: 看分布式权重的四步梯度生命周期。首先分组 GEMM 计算未分片的全量专家权重梯度；随后梯度必须进入通信层提供的暂存发送区 grad_buffer()；接着由 finalize_group_grads 发起 ReduceScatter；最后把归约后的分片累加进各卡各自的 sharded main_grad，供优化器更新。关键点在于第二步所需的缓冲区在框架层早已预先分配好。 -->

# Baseline scratch + copy burns 5.02 ms/iter exposed D2D
%% beat: suitor
![Suitor 1: Grouped GEMM writes fresh torch.empty scratch then D2D-copies to grad_buffer()](figures/d1_04_suitor_scratch.png){right 55%}
- Allocates fresh scratch wgrad every backward
- `finalize_group_grads` copies every expert wgrad
- !!79.10 GiB/iter!! D2D, `5.02 ms/iter` exposed
<!-- notes: 第一个基线方案是在 backward 中为分组权重梯度重新申请一块临时显存，让 GEMM 先写入临时张量，再在 finalize_group_grads 阶段逐专家执行设备内 D2D 拷贝，把数据搬进发送缓冲区。在 64 卡 GB300 NVFP4 82 层 MoE 上，这种额外申请加拷贝带来了高达每步 79.10 GiB 的 D2D 流量与 5.02 毫秒的暴露延迟。 -->

# Naive buffer reuse corrupts recycled buffers and breaks E_leader
%% beat: suitor
![Suitor 2: naive main_grad shape mismatch, E_leader crash, and accumulate=True corruption](figures/d1_05_suitor_naive.png){right 55%}
- Sharded `main_grad` shape != full `[Out, In]`
- `E_leader` followers crash without `grad_buffer()`
- !!`accumulate=True` corrupts!! recycled transient buffers
<!-- notes: 第二个想当然的方案是直接把普通 DDP 的 main_grad 融合逻辑套用到分布式权重上，这会触发三处严重错误。第一，main_grad 本身是分片形状，根本装不下全量梯度；第二，如果直接假设每个专家都有 grad_buffer()，E_leader 模式里的跟随参数会报错崩溃；第三，发送缓冲区是跨步复用的暂存区，若沿用 accumulate=True 会把旧步残留梯度错误累加进去。 -->

# Blanket `not is_dist_weight` guard blocks every distributed group
%% beat: villain
![Villain: blanket guard rejects E_single and E_list into scratch + D2D copy](figures/d1_06_villain.png){full}
> Neither GEMM speed nor `ReduceScatter` is broken: ==blanket exclusion== forces D2D copies
<!-- notes: 根因并不是 GEMM 内核或集合通信本身慢，而是 TransformerEngine 分组算子入口处一道一刀切的静态守卫。如图所示，无论是 E_single 还是 E_list，只要检测到 is_dist_weight 为真，代码就直接关闭 main_grad 融合并退回临时张量路径，白白把早已准备好的 grad_buffer() 晾在一边，逼着下游再做一次全量拷贝。 -->

# Keep scratch isolation or risk silent buffer corruption?
%% beat: dark
![Dilemma: (a) keep scratch -> D2D waste vs (b) force grad_buffer -> stale accumulation & crash](figures/d1_07_dark.png){full}
<!-- notes: 这构成了明显的两难困境。左边面板 a 显示如果维持临时张量隔离，虽然可以安全兼容 E_leader 模式并避开缓冲区脏数据，但 82 层 MoE 每步都要承受庞大的显存申请与 D2D 拷贝开销。右边面板 b 显示如果硬切到 grad_buffer()，只要少校验一个跟随参数或忘记关闭累加标志，就会立刻导致崩溃或数值静默出错。 -->

# 84.6% of total D2D traffic is redundant expert wgrad copying
%% beat: observation
![D2D traffic breakdown on 64x GB300: ~67 GiB/iter eliminable expert wgrad vs 12.19 GiB/iter other](figures/d1_chart_d2d_share.png){right 60%}
- Baseline total D2D: `79.10 GiB/iter`
- Remaining non-wgrad D2D: `12.19 GiB/iter`
- Eliminable expert wgrads: !!~67 GiB/iter (84.6% derived)!!
<!-- notes: PR #4101 在 64 卡 GB300 NVFP4 82 层 MoonEP 全图训练上的 nsys 与 ntrace 剖析揭示了惊人事实：基线每步 79.10 GiB 的总 D2D 流量中，只有 12.19 GiB 来自其他不可消除的操作；其余约 67 GiB、高达 84.6% 的 D2D 拷贝流量，全部来自把专家权重梯度从临时缓冲搬运到 grad_buffer() 的冗余操作。 -->

# Insight: validate group buffers and overwrite `grad_buffer()` directly
%% beat: insight
![Existing scratch+copy vs Ours direct grad_buffer() write with overwrite mode](figures/d1_08_insight.png){full}
> ==Direct `grad_buffer()` wgrad dispatch== eliminates scratch + D2D when all members validate
<!-- notes: 核心洞察因此非常清晰：既然每个分布式权重早就自带可复用的 grad_buffer()，只需在分组校验全部通过后让分组 GEMM 以覆盖写模式直接写入该缓冲区，就能彻底省掉临时张量申请与 D2D 拷贝；而对于 E_leader 等部分绑定组，则优雅回退到临时张量路径，兼顾零拷贝性能与向后兼容性。 -->

# Three steps to deploy direct `grad_buffer()` dispatch safely
%% beat: challenges
- ❶ Validate all group members and fall back cleanly → ==Group Buffer Gate==
- ❷ Prevent stale accumulation on recycled buffers → ==Overwrite Semantics==
- ❸ Eliminate 6 duplicated backward branches → ==Unified `_common.py` Dispatch==

# Centralized `ops/_common.py` dispatch powers both grouped ops
%% beat: overview
![Overview: 1 Group Buffer Check -> 2 Overwrite Flag -> 3 Unified GroupedLinear & GroupedMLP](figures/d1_09_overview.png){full}
<!-- notes: 这是改造后的完整架构图。所有分组输入首先进入 ops/_common.py 中的统一调度中心：徽章 1 执行整组 grad_buffer() 合法性检验，若全部返回有效张量才启用直写；徽章 2 自动为分布式权重返回 overwrite 标志；徽章 3 将同一套调度接口无缝接入 GroupedLinear 与融合 GroupedMLP 的全部反向路径。 -->

# ❶ Leader-only groups lack follower `grad_buffer()` tensors
%% beat: quest
![Quest 1 problem: E_leader W0 has grad_buffer() while followers W1, W2 return None](figures/d1_10_q1_problem.png){full}
<!-- notes: 来看挑战一的 E_leader 兼容性陷阱。在这类权重组中，只有组长 W0 实现了 grad_buffer() 接口，而跟随者 W1 和 W2 根本没有该方法或返回 None。如果反向传播直接按单成员调用 get_main_grad_from_param，就会在跟随者处抛出 RuntimeError，或者产生混杂缓冲区导致分组 GEMM 失败。 -->

# ❶ Strawman: checking only `weights[0]` crashes on followers
%% beat: strawman
![Strawman: inspecting leader W0 only fails when expanding grad_buffer() across followers](figures/d1_11_q1_straw.png){full}
<!-- notes: 一个常见的偷懒做法是只检查 weights[0] 是否为分布式权重并拥有 grad_buffer()，然后对整组无条件展开调用。对 E_leader 来说这会立刻踩雷：组长通过了检查，但后续列表推导式调用跟随者的 grad_buffer() 时直接触发 AttributeError 或传回空指针，同时过早触发 W0 的回调函数也会破坏部分组的契约。 -->

# ❶ `get_main_grad_buffers_for_group` validates every member first
%% beat: mechanism
![Group validator step 1: input weight groups](figures/d1_12_q1_mech_s1.png){full}
--
![Group validator step 2: callable and non-None check across all members](figures/d1_12_q1_mech_s2.png){full}
--
![Group validator step 3: direct grad_buffer() vs safe scratch fallback](figures/d1_12_q1_mech_s3.png){full}
> Any missing `grad_buffer()` returns `None` for the whole group, keeping `E_leader` intact
<!-- notes: 分步看徽章 1 的整组校验机制。第一步列出三类输入组。第二步蓝色框展示 get_main_grad_buffers_for_group：当启用 accumulate_into_main_grad 且为分布式权重时，先确认组内所有权重都具备可调用的 grad_buffer 属性，再收集列表并检查是否全非空。第三步完成分流：E_single 和 E_list 进入直写路径，E_leader 整组返回 None 并安全回退到临时张量。 -->

# ❷ Recycled `grad_buffer()` retains stale bytes across iterations
%% beat: quest
![Quest 2 problem: reused RS buffer carries iter t-1 data, corrupted by accumulate=True](figures/d1_13_q2_problem.png){full}
<!-- notes: 再看挑战二的数值正确性问题。右下方对比揭示了核心差异：普通 DDP 的 main_grad 在每步开始前会统一清零，允许反向 GEMM 使用 accumulate=True 做累加；而分布式权重的 grad_buffer() 只是一个跨迭代周期循环利用的 ReduceScatter 发送区，里面残存着上一步未清零的数据，一旦累加就会彻底算错。 -->

# ❷ `get_accumulate_flag_in_param` forces `accumulate=False` overwrite
%% beat: mechanism
![Overwrite flag step 1: DDP/FSDP vs DistributedWeight inputs](figures/d1_14_q2_mech_s1.png){full}
--
![Overwrite flag step 2: DistributedWeight returns False for GEMM overwrite](figures/d1_14_q2_mech_s2.png){full}
> GEMM overwrites `grad_buffer()` in one shot; `finalize_group_grads` handles accumulation into `main_grad`
<!-- notes: 第一步区分普通权重与分布式权重。第二步蓝色框展示 get_accumulate_flag_in_param 的修改：只要 is_distributed_weight(w) 为真，就直接返回 False，指示分组 wgrad GEMM 以覆盖写方式直接覆写 grad_buffer()；真正的梯度累加依然安全留给下游 finalize_group_grads 在分片后的 main_grad 上完成。 -->

# ❸ Six duplicated wgrad sites across `GroupedLinear` and `GroupedMLP`
%% beat: quest
![Quest 3 problem: 6 duplicated wgrad buffer branches across GroupedLinear and GroupedMLP](figures/d1_15_q3_problem.png){full}
<!-- notes: 看挑战三的工程与维护难题。改造前，GroupedLinear 的传统 _fuser_backward、新增的 _fuser_backward_grouped_tensor，以及融合算子 GroupedMLP 的 _prepare_weight_grad 分别在 single_grouped_weight 与列表模式下各自写了分叉逻辑，多达六处重复判断很容易在后续迭代中出现行为漂移或漏改回退逻辑。 -->

# ❸ Unified `_common.py` dispatch covers every grouped wgrad path
%% beat: mechanism
![Unified dispatch step 1: single_grouped_weight packed view](figures/d1_16_q3_mech_s1.png){full}
--
![Unified dispatch step 2: per-expert list and GroupedTensor dispatch](figures/d1_16_q3_mech_s2.png){full}
> Eliminates 6 per-site branches; unit tests assert pointer identity into `finalize_group_grads`
<!-- notes: 第一步展示 single_grouped_weight=True 路径：无论 GroupedLinear 还是 GroupedMLP，统一从 _common.py 获取 main_grads[0] 并通过 view_main_grad_as_grouped_buffer 视图化为 [E, Out, In]。第二步展示列表与 GroupedTensor 路径：直接把 main_grads 列表与覆盖写标志传给分组 GEMM，消除了六处重复分支，并通过指针一致性单测严格验证。 -->

# Putting it together across all three weight group patterns
%% beat: together
![End-to-end flow for E_single, E_list, and E_leader](figures/d1_17_together.png){full}
<!-- notes: 把三个机制串起来看三类样本的端到端执行流。第一行 E_single 通过校验后由 GEMM 覆盖写入打包的 grad_buffer()，直接进入 ReduceScatter 零拷贝；第二行 E_list 对 E 个专家逐一直接写入各自缓冲区，同样零拷贝；第三行 E_leader 检测到跟随者缺少接口后整组优雅回退到临时张量，确保历史兼容。 -->

# Evaluation: 64x GB300 NVFP4 82-layer MoE validation
%% beat: setup
- **Cluster & Model**: `64x GB300` NVFP4, 82-layer hybrid MoE (`MoonEP` full-iteration CUDA graph, 250 iters, `nsys` + `ntrace`)
- **Unit tests**: `test_grouped_mlp.py` & `test_ops_grouped_linear_distributed_weight.py` (pointer identity)
- **Q1** D2D copy volume & stall reduction · **Q2** Step time & HBM impact · **Q3** Disclosed boundaries

# Cuts D2D volume 6.49x and exposed D2D stall 5.52x
%% beat: result
![64x GB300 D2D volume 79.10 -> 12.19 GiB/iter and exposed D2D 5.02 -> 0.91 ms/iter](figures/d1_chart_d2d.png){right 60%}
- ❶+❷+❸ cut total D2D `79.10 → 12.19 GiB/iter` (`-84.6%`*)
- Exposed D2D drops `5.02 → 0.91 ms/iter` (`5.52x`*)
- Bit-consistent iter-1 loss and grad norm
> Eliminates ~67 GiB/iter of expert wgrad D2D copies (*derived percentages/ratios)

# Steady-state p50 step improves ~23 ms (~1.0%) with 0 extra HBM
%% beat: breakdown
![Exposed D2D saved 4.11 ms vs p50 step saved ~23 ms and 0 GiB extra HBM](figures/d1_chart_impact.png){right 60%}
- Steady-state p50 step: !!~23 ms faster (~1.0% throughput)!!
- Zero extra allocated HBM; `pylint 10.00/10`
- **Not disclosed**: baseline absolute step ms, `GroupedLinear` vs `GroupedMLP` split, BF16/MXFP8 cluster numbers
> Savings exceed raw exposed D2D (`4.11 ms`*) by avoiding scratch alloc and copy scheduling overhead

# Summary
%% beat: summary
- Scratch wgrads burned **79.10 GiB/iter** D2D (**5.02 ms/iter** exposed) on 64× GB300 MoE
- ==Direct `grad_buffer()` dispatch==: ❶ group validation, ❷ `accumulate=False` overwrite, ❸ unified `_common.py`
- Result: **79.10 → 12.19 GiB/iter** D2D, **5.02 → 0.91 ms/iter** exposed D2D, **~23 ms (~1.0%)** faster p50 step, **0** extra HBM
- `github.com/NVIDIA/TransformerEngine/pull/4101` · Thanks! Questions?
%% qr: https://github.com/NVIDIA/TransformerEngine/pull/4101
