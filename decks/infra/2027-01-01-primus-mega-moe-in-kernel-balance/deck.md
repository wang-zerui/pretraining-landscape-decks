---
title: "In-Kernel Expert Balance for Fused MegaMoE"
authors: "Pretraining Infra Survey (Source: AMD-AGI/Primus PR #1801 & #1722)"
affiliations: "Primus · Primus-Turbo MegaMoE · AMD Instinct MI455X (gfx1250)"
venue: "Industrial Pretraining Infra Landscape (2026)"
url: "github.com/AMD-AGI/Primus/pull/1801"
theme: light
font: FreeSans
accent: "#1F4E79"
problem: "#C00000"
good: "#2E7D32"
page_numbers: true
minutes: 12
---

<!-- story:
plot: P1 indictment (external dispatcher replication cannot run with MegaMoE; naive per-forward caches freeze under precision-aware optimizers) + P3 hidden slack window (micro-batch accumulation allows step-scoped lending and single last-MB slot gather)
mcguffin: "step-scoped in-kernel lending"
villain: monolithic MegaMoE dispatch-GEMM-combine fusion strips external dispatcher hooks while recompute, eval, and 278 KB LDS backward kernels break naive slot accumulation
bar: balance skewed MoE experts inside a single fused BF16 MegaMoE launch on gfx1250 without losing fusion, corrupting micro-batch gradients, or deadlocking RCCL
pain: +10.22% tokens/s/GPU left on the table under skewed routing (bias std=1.0 on 4x MI455X DS-V3 EP4) because fused MegaMoE rejects external replica dispatchers
suitors: external dispatcher replication #1508 (dies: rejected by validate_moe_replica when use_turbo_mega_moe is enabled), naive per-forward lending + w._version cache (dies: recompute/eval miscounts micro-batches and precision-aware optimizer leaves weights frozen), eager per-MB gather + unordered DDP overlap (dies: pays extra gather per MB and deadlocks gfx1250 LDS 278 KB + 85 KB > 328 KB)
dark: keeping staged DeepEP loses MegaMoE fusion, yet fusing MoE leaves no dispatcher hook to balance skewed experts without breaking recompute, caches, or CU LDS -> impossible?
turn: lending busiest ranks' hot experts inside fused_mega_moe once per optimizer step and gathering slots only on the last micro-batch recovers +10.22% tokens/s/GPU at std=1.0 on 4x MI455X (-2.43% uniform, <=0.16% off-state)
tags: ❶ In-kernel slot lending inside fused_mega_moe  ❷ Grad-gated micro-batch counting & weight-generation sync  ❸ Early reduce-scatter drain & last-microbatch slot gather
release: +10.22% tokens/s/GPU at router bias std=1.0 on 4x MI455X DS-V3 EP4 (+9.4% tokens/s/GPU on Muse Spark 816B-A42B MegaMoE proxy)
url: https://github.com/AMD-AGI/Primus/pull/1801
-->

# Fused MegaMoE eliminates dispatchers—and loses replica balance
%% beat: hook
![Fused MegaMoE stalls all EP ranks on hot expert E0](figures/m1_01_hook.png){right 55%}
- `fused_mega_moe` merges dispatch, GEMMs, and combine into one launch
- Skewed routing stalls Ranks 1–3 behind hot Rank 0
- !!External replica dispatchers (`#1508`) are rejected!!
<!-- notes: 这是目前工业界超大规模 MoE 训练面临的真实冲突：Primus-Turbo 的 fused_mega_moe 算子把路由分发、双层分组 GEMM 和合并规约全部塞进单个融合核函数里，消除了外部通信框架的启动开销。但一旦路由倾斜，热点专家 E0 所在的 Rank 0 会成为木桶短板，逼迫空闲的 Rank 1..3 集体在核内屏障等待；而此前依赖外部 DeepEP 分发器的动态副本技术在这里直接被禁用。 -->

# Skewed routing hides a 10.22% throughput gap in MegaMoE
%% beat: stakes
%% big: +10.22%
%% sub: tokens/s/GPU recovered on 4x MI455X 4-layer DeepSeek-V3 EP4 proxy at router bias std=1.0
%% source: AMD-AGI/Primus PR #1801 & #1722 (BF16 fused_mega_moe, synthetic routing, gfx1250)
<!-- notes: 实测代价非常直观：在四卡 AMD Instinct MI455X 节点上运行四层 DeepSeek-V3 EP4 代理基准时，一旦路由器偏置标准差升至 1.0，路由倾斜就会白白吞噬掉高达 10.22% 的单卡 tokens/s 吞吐。如何在不拆散单个融合算子的前提下重新找回这 10.22% 的吞吐收益，正是本文要解决的核心工程靶标。 -->

# Running example: 4 EP ranks, 8 experts, 4 lent slots
%% beat: background
![Running Toy: 4 EP Ranks on MI455X with E0..E7 and Slots S0..S3](figures/m1_02_bg_toy.png){full}
<!-- notes: 这是贯穿全篇的运行示例：我们在单节点 4 张 MI455X GPU 上运行 EP=4 的 MoE 层，共有 8 个逻辑专家 E0 到 E7。Rank 0 拥有热点专家 E0 和 E1，Rank 1 拥有较轻的 E2 和 E3，每张卡还预留了 4 个借用槽位 S0..S3。一个训练步包含两个微批次 MB0 与 MB1，随后执行 DDP 梯度规约和一次优化器更新 step。 -->

# MegaMoE replaces DeepEP and GroupedGEMM with one fused op
%% beat: background
![Baseline: Staged DeepEP + GroupedGEMM vs Fused MegaMoE](figures/m1_03_bg_baseline.png){full}
<!-- notes: 先看基线架构对比。左侧是传统的分阶段路径：路由器输出后先经过 Python 可见的 DeepEP 分发器，再进入分组 GEMM，因此 #1508 可以轻松在分发器层截胡并重映射路由。右侧是 Primus-Turbo 的 MegaMoE：路由器直接把隐藏状态和 Top-K 索引喂给 fused_mega_moe，分发、FC1、激活、FC2 与合并全部黑盒化，外部没有任何 Python 张量拦截点。 -->

# Suitor 1: external dispatcher replication rejects MegaMoE
%% beat: suitor
![Suitor 1: validate_moe_replica rejects use_turbo_mega_moe](figures/m1_04_suitor_external.png){right 55%}
- `validate_moe_replica` explicitly rejects `use_turbo_mega_moe`
- MegaMoE bypasses both DeepEP and all-to-all dispatchers
- !!Cannot share slots or intercept routes outside kernel!!
<!-- notes: 第一个自然想法是直接复用已有的外部动态副本方案 #1508。但正如启动校验 validate_moe_replica 所示，开启 use_turbo_mega_moe 时系统会直接报错拒绝。因为 MegaMoE 彻底取代了 DeepEP 与 alltoall 分发器，外部副本路由器根本拿不到分发中间张量，也无法共享权重槽位。 -->

# Suitor 2: naive forward lending freezes weights and miscounts
%% beat: suitor
![Suitor 2: Recompute double-counts forwards and precision optimizer skips w._version](figures/m1_05_suitor_naive.png){right 55%}
- Recompute and eval run forwards without stepping
- Precision-aware optimizer never bumps `w._version`
- !!Gathers on the wrong microbatch and trains stale weights!!
<!-- notes: 第二个思路是在每次 forward 时直接统计并触发核内借用与归集。但有两个致命漏洞：首先，重计算第一遍无梯度前向、验证集前向和流水线预热都会调用 forward 却不配对反向或优化器更新，导致微批次计数器错位、槽位梯度泄漏；其次，高精度优化器更新 BF16 权重时不递增 PyTorch 的 w._version，按版本号缓存的借用权重会在整轮训练里永远停留在第 0 步。 -->

# Villain: opaque fusion and multi-pass lifecycles break naive hooks
%% beat: villain
![Villain: Opaque Kernel, Uncounted Passes, and LDS Contention](figures/m1_06_villain.png){full}
> Neither `fused_mega_moe` nor DDP overlap is broken: ==host-side pass blindness and CU LDS limits== break naive balance
<!-- notes: 真正的结构性反派并不是融合算子本身，而是三层耦合矛盾：第一，算子内部黑盒化使外部无法介入调度；第二，Megatron 训练循环里穿插着无梯度重计算、评估、中断反向以及不改版本号的优化器更新；第三，MI455X 上 MegaMoE 反向内核独占每个计算单元 278,528 字节 LDS（总量 327,680 字节），与需要 85,472 字节 LDS 的 RCCL 集合通信并发时会引发硬件级互锁死锁。 -->

# Fusing MoE wins launches yet blocks balance and LDS sharing
%% beat: dark
![Dark dilemma: (a) staged dispatcher loses fusion vs (b) fused MegaMoE stalls on skew](figures/m1_07_dark_dilemma.png){full}
<!-- notes: 这将系统逼入了两难绝境：向左退回分阶段 DeepEP 虽然能用外部动态副本消除热点等待，却白白丢失了 MegaMoE 融合算子省下的调度与显存往返红利；向右坚持单核融合又会在倾斜专家 E0 上被 Rank 0 拖垮，且一旦强行加进核内借用又面临微批次错乱、权重缓存过期与 LDS 死锁三重风险。 -->

# Fact: skewed routing unlocks +10.22% throughput on MI455X
%% beat: observation
![Measured MI455X results: +10.22% DS-V3 EP4 skewed and +9.4% Muse Spark MegaMoE](figures/m1_chart_obs.png){full}
<!-- notes: 在 4 卡 MI455X 上的实测数据打破了僵局。左图展示 4 层 DeepSeek-V3 EP4 代理测试：在 bias std=1.0 倾斜负载下，核内平衡恢复了 +10.22% 的 tokens/s/GPU 吞吐；而在均匀路由下仅付出 -2.43% 的轻量开销，关闭时与基线误差在 0.16% 以内。右图则显示同期 Muse Spark 4L EP4 代理栈整体步时从 1.000 降至 0.914（+9.4% 吞吐）。 -->

# Insight: lend weights in-kernel per step, gather slots once
%% beat: insight
![Before: Rank 0 executes all E0 vs Ours: step-scoped in-kernel lending](figures/m1_08_insight.png){full}
> ==Step-scoped in-kernel lending== freezes one lent plan per optimizer step and gathers slot gradients once on the final microbatch
<!-- notes: 我们的核心洞察在于利用“优化器更新步内权重恒定、微批次梯度可累加”的时间窗口：无需每微批次重新借用或归集权重，而是在同一代权重周期内把热点专家 E0 一次借入空闲槽位 S0，并在融合核内部完成切分执行；前序微批次只累加槽位梯度，直到最后一个微批次反向才把 S0 的梯度一次性拉回 Rank 0。 -->

# Three challenges for step-scoped in-kernel lending in Primus
%% beat: challenges
- ❶ Share hot experts inside `fused_mega_moe` without slowing uniform steps → ==In-Kernel Slot Lending==
- ❷ Keep plans & counts exact across recompute, eval, and optimizer steps → ==Step-Tied Weight Generation==
- ❸ Drain DDP reduce-scatters safely and gather before owner `dW` hooks → ==Ordered Last-MB Gather==
<!-- notes: 把“按步作用域的核内借用”落地到 Primus，必须依次攻克三个工程挑战：第一，在单次融合核内完成规划门控与热点借用，避免均匀分布下做无用功；第二，隔离评估与重计算首遍前向，把借用规划与权重生命周期死死锚定到优化器 step；第三，确保最后微批次先汇总槽位梯度再触发 DDP 规约，并消除 MI455X 的 LDS 死锁。 -->

# MegaMoEBalancedExperts coordinates lending, lifecycle, and DDP order
%% beat: overview
![Overview: MegaMoEBalancedExperts, InKernelBalance, fused_mega_moe, and DDP sync](figures/m1_09_overview.png){full}
<!-- notes: 这是 Primus 中完整的技术总览。最左侧 MegaMoEBalancedExperts 在进入算子前先过滤掉评估与无梯度前向，并维护 InKernelBalance 微批次计数器；中间进入 Primus-Turbo 的 fused_mega_moe，在超过 10% 平均负载门槛时把 Rank 0 的 E0 借入 Rank 1 槽位；最右侧在最后一个微批次执行 slot gather，并由补丁保障反向前排空已发出的 reduce-scatter 且在优化器更新后推进权重代数。 -->

# ❶ Rigid fused launches stall; naive lending hurts uniform batches
%% beat: quest
![Quest 1 Problem: Unbalanced stall vs uniform lending overhead](figures/m1_10a_q1_problem.png){full}
<!-- notes: 先看挑战一的现场矛盾。左图显示无平衡时 Rank 0 独自吞下全部 E0 token，Rank 1 早早做完 E2/E3 只能空转等待；右图则是另一极端——如果遇到本来就很均衡的微批次也强行拷贝权重并触发槽位归集，额外的显存复制和同步开销反而会让步时倒退。 -->

# ❶ InKernelBalance lends hot experts into peer slots inside one launch
%% beat: mechanism
![Quest 1 step 1: detect E0 overload above 10% mean-load gate](figures/m1_10_q1_mech_s1.png){full}
--
![Quest 1 step 2: BalanceConfig lends E0 to Rank 1 slot S0](figures/m1_10_q1_mech_s2.png){full}
--
![Quest 1 step 3: Rank 1 executes E0' inside the same fused_mega_moe launch](figures/m1_10_q1_mech_s3.png){full}
<!-- notes: 来看挑战一的三步机制。第一步，InKernelBalance 携带 BalanceConfig(layer, slots=4, max_lend=8) 检查当前倾斜度，只有能把最忙 Rank 负载降低超过平均负载 10% 时才通过 min_gain_permille 门控。第二步，核内调度器把 Rank 0 的热点 E0 借出给空闲 Rank 1 的槽位 S0，单步单卡最多借出 max_lend=8 个专家。第三步，在同一次 fused_mega_moe 启动内，Rank 0 与 Rank 1 并行计算各自切分后的 E0 与 E0'，彻底抹平计算长尾。 -->

# ❷ Recompute, eval, and versionless optimizers break naive step state
%% beat: quest
![Quest 2 Problem: Recompute no-grad, PP warmup, and unchanged w._version](figures/m1_11a_q2_problem.png){full}
<!-- notes: 接着看挑战二的三重陷阱。第一，开启重计算时首遍无梯度前向走普通分段路径后会把权重的 grad_added_to_main_grad 置位，导致反向重放时 DDP 钩子误以为已累加而跳过写入；第二，流水线预热或评估不会走进 optimizer.step()，会让 next_microbatch 计数器偏离 0；第三，高精度优化器原地刷新 BF16 参数却不更新 w._version，版本号缓存会永久失效。 -->

# ❷ MegaMoEBalancedExperts gates counting and ties state to steps
%% beat: mechanism
![Quest 2 step 1: gate on training & grad_enabled and clear grad_added_to_main_grad](figures/m1_11_q2_mech_s1.png){full}
--
![Quest 2 step 2: pass guard wraps forward_backward_func with restart and gather checks](figures/m1_11_q2_mech_s2.png){full}
--
![Quest 2 step 3: optimizer.step() triggers advance_weight_generation()](figures/m1_11_q2_mech_s3.png){full}
<!-- notes: 挑战二的解法分三步锁死生命周期。第一步，MegaMoEBalancedExperts.forward() 先把非训练或无梯度调用转给父类分段执行，进入平衡算子前主动将 w1/w2 的 grad_added_to_main_grad 清零以防重计算误伤。第二步，patch_mega_moe_weight_generation 包装 forward_backward_func，每次前反向前调 restart_balance_counts() 归零计数，重放前调 check_grads_gathered() 校验旧梯度已排空，PP 预热则调用 reset() 清槽。第三步，仅在 optimizer.step() 结束后调用 advance_weight_generation() 刷新借用规划与权重。 -->

# ❸ Early DDP hooks and 278 KB LDS kernels deadlock MI455X
%% beat: quest
![Quest 3 Problem: 278 KB MegaMoE + 85 KB RCCL exceeds 328 KB LDS, or DDP reduces early](figures/m1_12a_q3_problem.png){full}
<!-- notes: 挑战三直击硬件与反向时序。左侧是 MI455X 计算单元的硬约束：MegaMoE 反向内核占用 278,528 字节 LDS，而每个 CU 总容量只有 327,680 字节；若此时另行并发一个需要 85,472 字节的 RCCL reduce-scatter，当 Rank 0 先起 MegaMoE、Rank 1 先起 RCCL 时，双方都在等对方的集合通信却都塞不进 LDS，任务直接卡死。右侧则说明若 DDP 在槽位梯度归集前就发起规约，Rank 1 槽位里的 dW 会直接丢失。 -->

# ❸ Early reduce-scatter drain and last-MB gather restore exactness
%% beat: mechanism
![Quest 3 step 1: before_backward_stage drains prior reduce-scatters](figures/m1_12_q3_mech_s1.png){full}
--
![Quest 3 step 2: MB0 keeps gather=False; last MB1 sets gather=True](figures/m1_12_q3_mech_s2.png){full}
--
![Quest 3 step 3: complete owner dW enters DDP main_grad and overlaps next reduce](figures/m1_12_q3_mech_s3.png){full}
<!-- notes: 挑战三用三步消除死锁并保证数学等价。第一步，before_backward_stage() 在每个 MegaMoE 反向阶段前调用 finish_issued_grad_reduce()，先排空此前发出的所有 reduce-scatter，确保所有卡步调一致且不与高 LDS 反向内核争抢 CU。第二步，InKernelBalance 只在最后一个微批次 MB1 把 gather 置为 True，此前微批次全部只在本地槽位累加，省去冗余跨卡拉取。第三步，算子在返回 dW 前完成槽位归集，DDP 钩子随后照常把完整梯度写入 fp32 main_grad 并与后续层重叠。 -->

# End-to-end 2-microbatch step on Rank 0 and Rank 1
%% beat: together
![Putting it together: 2-microbatch step timeline across Rank 0, Rank 1, and Generation](figures/m1_13_together.png){full}
<!-- notes: 把全部机制串成完整的两微批次训练步时间轴：MB0 前向时 Rank 0 触发规划并把 E0 借给 Rank 1 的 S0，此时 gather=False；MB1 前向复用同一代权重与借用规划，并把 next_mb 从 1 翻回 0 且标记 gather=True。反向阶段先排空前期通信、在 MB1 中先暂存 S0 梯度，直到最后的 MB0 反向阶段一次性把 S0 梯度汇总给 Rank 0 并交给 DDP；最后 optimizer.step() 推进权重代数，开启下一轮平衡。 -->

# Evaluation: 4x MI455X proxies and configuration boundaries
%% beat: eval-setup
- **Questions**: (Q1) skewed throughput gain (`#1722`)? (Q2) uniform overhead & off-state parity? (Q3) Muse Spark `mi455x_v11` stack & limits (`#1801`)?
- **Hardware**: 4x AMD Instinct MI455X (`gfx1250`), `EP=4, TP=1, BF16`
- **Workloads**: 4-layer DeepSeek-V3 proxy (`#1722`, synthetic routing); 4-layer Muse Spark 816B-A42B proxy (`#1801`, GBS 48)
<!-- notes: 评估围绕三个核心问题展开：第一，在倾斜路由下核内借用能否切实恢复吞吐（对应 ❶）；第二，均匀路由或关闭选项时开销与数值是否可控（对应 ❷ 与 ❸）；第三，在完整 Muse Spark MI455X 训练栈中整体收益与边界如何。测试均运行在 4 卡 MI455X EP4 BF16 代理配置上。 -->

# In-kernel balance recovers +10.22% throughput under skewed routing
%% beat: results
![Eval results: +10.22% skewed DS-V3 EP4 throughput and mi455x_v11 kernel savings](figures/m1_chart_eval.png){full}
<!-- notes: 实验结果给出明确答案。左图在 4 卡 MI455X 4 层 DeepSeek-V3 EP4 代理中：以默认倾斜 BF16 MegaMoE（偏置 std=1.0）为 100%，开启核内平衡后单卡吞吐跃升至 110.22%（净增 +10.22%），与挑战一的设计预期吻合；关闭选项时步时与基线误差不超过 0.16% 且训练 loss 完全一致。右图展示同 PR 合入的配套优化：后置专家范数调优降低 41% 耗时，融合 Adam+Clip 降低 10% 优化器耗时，带动 Muse Spark MegaMoE 步时整体缩减 8.6%（+9.4% 吞吐）。 -->

# Uniform routing costs -2.43%; strict gfx1250 and graph bounds apply
%% beat: limits
- **Uniform routing** (`std=0`): `-2.43%` tokens/s/GPU (plan + slot overhead)
- **Hardware & dtype**: `gfx1250` only, `bf16=True`, `add_bias_linear=False`, `1 < EP <= 8`, `TP=1`
- **Unsupported**: CUDA graphs, `delay_wgrad_compute`, `deepseek_v4`, `patch_zero_bubble`, `enable_odc_lb_mini`, `moe_replica`
- **Undisclosed**: `Primus-Turbo#959` internal C++/FlyDSL source & long-run convergence
<!-- notes: 必须坦诚呈现开销与边界。当路由本身完全均匀时，核内平衡会带来 -2.43% 的轻微吞吐回退；此外 rocm_arg_validation.py 严格限定该特性仅支持 gfx1250、BF16 无偏置、TP=1 且 1 < EP <= 8，并显式拒绝 CUDA 图、延迟 wgrad、零气泡流水线及外部 moe_replica。配套 Primus-Turbo#959 的底层 FlyDSL 实现细节与长训收敛曲线尚未在 Primus PR #1801 中披露。 -->

# Summary: step-scoped in-kernel lending balances fused MegaMoE
%% beat: summary
%% qr: https://github.com/AMD-AGI/Primus/pull/1801
- **Pain & Insight**: MegaMoE rejects `#1508` (`+10.22%` lost); lend per step, gather last MB
- **❶ In-kernel lending**: `slots=4, max_lend=8` gives **+10.22% tok/s/GPU** (`-2.43%` uniform)
- **❷ Step lifecycle**: Grad gating + `advance_weight_generation()` prevents stale caches
- **❸ Safe backward**: Early drain avoids LDS deadlock; `<=0.16%` off-parity
<!-- notes: 总结全篇：外部副本方案无法切入融合型 MegaMoE，倾斜负载导致 10.22% 吞吐损失。通过“按步作用域的核内借用”，我们在单次 fused_mega_moe 启动内借出热点专家，以梯度使能与权重代数精确对齐微批次和重计算生命周期，并在最后微批次归集槽位梯度与排空 RCCL 以规避 MI455X LDS 死锁，最终在 4x MI455X 上实现 +10.22% 吞吐增益。详细代码与复现脚本见 AMD-AGI/Primus PR #1801。 -->
