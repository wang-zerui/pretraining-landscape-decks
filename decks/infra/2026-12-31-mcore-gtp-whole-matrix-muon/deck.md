---
title: "Whole-Matrix GTP Routed-Expert Placement for Comm-Free Muon"
authors: "Pretraining Infra Survey (Source: NVIDIA Megatron-LM PR #10939)"
affiliations: "Megatron-Core · EGTP_remat · 256-512 GB300 GPUs"
venue: "Industrial Pretraining Infra Landscape (2026)"
url: "github.com/NVIDIA/Megatron-LM/pull/10939"
theme: light
font: FreeSans
accent: "#1F4E79"
problem: "#C00000"
good: "#2E7D32"
page_numbers: true
minutes: 12
---

<!-- story:
plot: P1 indictment (row_shard forces Muon exchange) + P2 unnoticed fact (expert axis yields whole local 2D matrices)
mcguffin: "expert-axis whole-matrix ownership"
villain: per-expert row sharding across EGTP ranks splits every 2D matrix so Muon must scatter/gather full matrices twice per step
bar: run 16-step polar-express Muon on 512-expert MXFP8 MoE across 256-512 GB300s without optimizer stalls or HBM blow-up
pain: 935.5 ms/step optimizer time (190 ms exposed Muon all-to-all stalls) and 216.6 GiB peak reserved memory at 256 GB300s (855.2 TFLOP/s/GPU)
suitors: row_shard + Muon all-to-all (dies: 190 ms exposed exchange and 72 GiB Muon allocator pool), drop EGTP sharding EGTP=1 (dies: 4x persistent weight and state HBM per rank)
dark: keeping EGTP=4 row-sharding stalls Muon 190 ms and bloats the allocator pool to 72 GiB, while dropping EGTP=1 multiplies persistent weight HBM 4x -> impossible?
turn: each EP rank already holds E_local=8 distinct [m,n] expert matrices (divisible by EGTP=4), so partitioning by expert index keeps persistent weight HBM identical while eliminating Muon A2A (measured on 256-512 GB300s, PR #10939)
tags: ❶ Partition ownership on the expert axis  ❷ Pack one AG & stacked RS in GTPPlacement  ❸ Skip Muon exchange & preserve row_shard DCP
release: 719.8 ms optimizer (-23.1%), 165.1 GiB peak HBM (-51.5 GiB / -23.8%), 929.6 TFLOP/s/GPU (+8.7%) on 256 GB300s (0.000% 100-step loss diff; +0.034% at 2,500 steps)
url: https://github.com/NVIDIA/Megatron-LM/pull/10939
-->

# EGTP shards every MoE expert, forcing Muon to re-assemble
%% beat: hook
![EGTP row_shard forces two exposed all-to-all exchanges in Muon](figures/d1_01_hook.png){right 55%}
- `EGTP_remat` shards routed-expert weights across ranks to save HBM
- Muon orthogonalizes complete `[m, n]` matrices via Newton-Schulz
- !!Two exposed all-to-all stalls!! hit every optimizer step

# Row-sharded Muon costs 935.5 ms optimizer time and 216.6 GiB HBM
%% beat: stakes
%% big: 935.5 ms
%% sub: baseline optimizer step time on 256 GB300 GPUs (216.6 GiB peak HBM, 855.2 TFLOP/s/GPU)
%% source: NVIDIA/Megatron-LM PR #10939 (55L/512E NT4-Ultra, 8K seq, MXFP8, EP64, EGTP4, steps 21-60 median)

# Running example: four EGTP ranks share eight EP-local experts
%% beat: background
![Toy: 4 EGTP ranks Rank 0..3 sharing 8 EP-local experts E0..E7](figures/d1_02_bg_toy.png){full}
<!-- notes: 这是贯穿全篇的运行示例。在一个 EP 组内部，单个 GPU 所在专家并行分区原本拥有 8 个本地路由专家 E0 到 E7，现在由 4 个 EGTP_remat rank（Rank 0 到 Rank 3）共同分摊权重存储。在默认的 row_shard 策略下，E0 到 E7 的每个权重矩阵都被按行切成 4 份 [m/4, n] 分布在 4 张卡上，其中蓝色高亮的 E0 和 E1 是后续观察焦点。 -->

# Baseline row-shard GTP overlaps Fwd/Bwd but stalls Muon
%% beat: background
![Baseline row_shard GTP + LayerShardedMuon dataflow across fwd, bwd, and Muon](figures/d1_03_bg_baseline.png){full}
<!-- notes: 看基线 row_shard 模式下的完整数据流。在前向和反向计算阶段，GTP 流提前通过 all-gather 拼出完整专家权重交给 Grouped GEMM，再用 reduce-scatter 把梯度归约回每张卡的 [m/4, n] 分片与 FP32 主权重上。但到了优化器更新阶段，由于每个专家的动量 m_t 和梯度分片散落在 4 张卡上，LayerShardedMuon 必须额外发起一轮 all-to-all 汇聚完整矩阵才能跑 Newton-Schulz，算完后再一次 all-to-all 散回分片。 -->

# Suitor 1: row-shard Muon exchange stalls 190 ms and bloats pool
%% beat: suitor
![Suitor 1: row_shard + Muon all-to-all stalls compute and swells allocator pool](figures/d1_04_suitor_rowshard.png){right 55%}
- `LayerShardedMuon` gathers `[m, n]` to a home rank
- No compute remains during `optimizer.step()` to hide A2A
- !!190 ms!! exposed stall + !!72 GiB!! allocator pool (`256 GPUs`)
<!-- notes: 第一个朴素方案就是沿用现有的 row_shard 加上 LayerShardedMuon 的动态重排。如图时间轴所示，因为反向计算早已结束，optimizer.step() 阶段没有任何前向或反向算力可以用来掩盖通信，导致 Gather 和 Scatter 两次 all-to-all 完全暴露在关键路径上。256 张 GB300 实测显示，仅专家 Muon 通信就卡住 190 毫秒，双流缓冲更把分配器池推高到 72 GiB。 -->

# Suitor 2: dropping EGTP multiplies persistent expert HBM 4x
%% beat: suitor
![Suitor 2: setting EGTP=1 removes Muon sync but replicates E0..E7 weights 4x](figures/d1_05_suitor_no_egtp.png){right 55%}
- Setting `EGTP=1` keeps every expert whole on every rank
- Eliminates optimizer-step all-to-all completely
- !!4x persistent weights & optimizer states!! per GPU (`512` experts)
<!-- notes: 第二个思路是干脆关闭专家权重分片（设 EGTP=1），让每张卡完整持有本地全部 E0 到 E7 权重、FP32 主权重和动量。这样优化器确实实现了零通信，但代价是失去了 EGTP 带来的显存分摊红利：持久参数和状态显存直接膨胀 4 倍，在 512 专家规模下迅速挤爆单卡 HBM 容量。 -->

# Villain: per-expert row sharding breaks 2D matrix locality
%% beat: villain
![Villain: per-expert row sharding splits single matrix E0 across 4 GPUs](figures/d1_06_villain.png){full}
> Neither Muon nor GTP collectives are broken: ==per-expert row sharding== destroys 2D matrix locality
<!-- notes: 真正的结构性反派并不是 Muon 正交化本身，也不是 GTP 集合通信，而是按“单专家行切分”这一默认维度。把 E0 这样一个完整的 [m, n] 二维矩阵硬生生切分到 4 张卡上，破坏了矩阵运算所需的局部性；每当需要执行二维矩阵级操作时，系统就不得不付出高昂的重聚与分发代价。 -->

# Row sharding stalls Muon while EGTP=1 explodes HBM
%% beat: dark
![Dark moment: (a) EGTP=4 row_shard stalls Muon vs (b) EGTP=1 replicates 4x HBM](figures/d1_07_dark_dilemma.png){full}
<!-- notes: 这把系统逼入了二选一的死胡同。看左图面板 a，保住 EGTP=4 的按行分片可以压低持久权重显存，却让 Muon 在优化器阶段暴露通信停顿并把缓冲池撑大；看右图面板 b，放弃 EGTP 分片虽然消除优化器通信，却让持久权重和动量显存翻 4 倍。难道 2D 优化器与权重分片注定不能兼得？ -->

# Fact: Muon A2A burns 190 ms while AG/RS copy adds 3 ms
%% beat: observation
![Observation on 256 GB300s: Muon A2A 190->13 ms and pool 72->11 GiB vs 3 ms copy](figures/d1_chart_obs_breakdown.png){full}
<!-- notes: 在 256 张 GB300 上的实测剖析揭示了突破口。左图对比了延迟构成：专家 Muon 的 all-to-all 通信原本独占 190 毫秒，而消除它之后骤降到 13 毫秒，净省 177 毫秒；相比之下，改变前反向集合打包方式带来的拷贝开销仅仅增加了约 3 毫秒（占单步 0.13%）。右图进一步显示，step-3 的专家 Muon 分配器池也从 72 GiB 陡降到 11 GiB。 -->

# Insight: partition ownership along the expert axis instead of rows
%% beat: insight
![Before: row_shard splits E0..E7 vs Ours: whole_matrix assigns E0,1 to R0, E2,3 to R1](figures/d1_08_insight.png){full}
> ==Expert-axis whole-matrix ownership== keeps per-rank bytes identical while making every owned matrix whole locally
<!-- notes: 核心洞察就在这里：MoE 层天然拥有多个彼此独立的专家矩阵（例如 E0 到 E7 共 8 个），只要专家数能被 EGTP 整除，我们根本不需要把单个矩阵切成四段。看对比图：左侧旧方案每张卡拿每个专家的 1/4；右侧新方案按专家维度切分所有权，Rank 0 完整持有 E0 和 E1，Rank 1 完整持有 E2 和 E3，其余槽位留空，每张卡的持久显存总量完全不变，却在本地就凑齐了完整二维矩阵。 -->

# Three challenges to realize whole-matrix GTP in MCore
%% beat: challenges
- ❶ Keep `row_shard` init RNG parity without empty-shard bloat → ==Owner Init & Empty Stubs==
- ❷ Gather/reduce scattered expert owners without symm-AG slowdown → ==Packed AG & Stacked RS==
- ❸ Make Muon skip A2A & keep DCP resumable across layouts → ==Placement Contract & DCP==
<!-- notes: 思路虽直白，但在 Megatron-Core 生产栈中落地必须跨过三道工程难关：第一，如何在改变存储切分后保持与 row_shard 一模一样的随机初始化权重序列，且不让非所属空张量污染优化器状态；第二，如何高效打包非连续归属的权重前向广播与反向梯度归约，同时绕开对称内存对打包 AG 的减速；第三，如何让 Muon 优化器和分布式检查点 DCP 透明适配新布局，而不改动上层模型代码。 -->

# GTPPlacement cleanly isolates whole-matrix ownership in MCore
%% beat: overview
![Overview: Shared GTP scheduler above WholeMatrixPlacement (1) Init, (2) AG/RS, (3) Muon/DCP](figures/d1_09_overview.png){full}
<!-- notes: 这是 PR #10939 在 Megatron-Core 中引入的统一 GTPPlacement 抽象总览。上层沿用完全相同的 GTP 调度器、预取链和 Transformer Engine 接口（mlp.py 与 TE 零修改）；下层由 WholeMatrixPlacement 实现三大模块：挑战一的专家所有权初始化与空分片过滤、挑战二的打包 All-Gather 与堆叠对称 Reduce-Scatter、以及挑战三的零通信 Muon 与双向 DCP 映射。 -->

# ❶ Naive per-rank init breaks RNG parity and leaks zero stubs
%% beat: quest
![Quest 1 problem: direct owner init breaks RNG parity; empty params pollute optimizer groups](figures/d1_10_q1_problem.png){full}
<!-- notes: 先看挑战一的陷阱。如果直接在每张卡上只初始化自己拥有的 E0 和 E1，由于各卡消费的随机数序列长度和顺序变了，初始权重将彻底偏离 row_shard 基线，无法做数值等价验证。另一方面，为了满足 TE GroupedLinear 的参数列表契约，非所属专家 weight2..7 仍需占位，若处理不当就会被优化器收入参数组，白白创建空桶与冗余调度开销。 -->

# ❶ Preserve row-shard RNG via one A2A and zero-row stubs
%% beat: mechanism
![Quest 1 step 1: TE initializes row_shard weights preserving exact RNG order](figures/d1_11_q1_mech_s1.png){full}
--
![Quest 1 step 2: single all_to_all_single redistributes full matrices to owners](figures/d1_11_q1_mech_s2.png){full}
--
![Quest 1 step 3: owners hold full matrices while non-owners hold empty stubs skipped by Muon](figures/d1_11_q1_mech_s3.png){full}
<!-- notes: 动画分三步展示 initialize_module() 的解法。第一步，先按默认 row_shard 在各卡上完成 TE 权重初始化（同时跳过对称 AG 池分配以防延迟 GC 死锁），完整保留原始 RNG 序列与高精度初值。第二步，执行一次 all_to_all_single 将 owner-major 堆叠的数据块重排并转置剥离填充行，把完整矩阵送到对应 owner 卡上。第三步，归属卡构建完整 [m, n] 参数（MXFP8 同时建好 rowwise 与 columnwise 双视图），非归属卡生成形状为 (0, n) 的空分片，并在 _get_param_groups 中因 numel()==0 被自动跳过。 -->

# ❷ Scattered owners and symmetric AG break naive collectives
%% beat: quest
![Quest 2 problem: registering packed AG buffers slows down; per-weight symm wgrad breaks stacking](figures/d1_12_q2_problem.png){full}
<!-- notes: 进入挑战二：前向与反向阶段的集合通信。首先，whole_matrix 每次需要把各卡不连续的多个拥有专家（外加 MXFP8 的块缩放因子）拼在一起广播，实测发现把这种打包 AG 暂存缓冲注册到 NCCL 对称内存窗口反而比普通显存更慢。其次，反向计算时每张卡都会产出全部 8 个专家的完整梯度，原有按单权重分配的对称写直达槽位与堆叠式 RS 打包无法兼容。 -->

# ❷ Pack plain-CUDA AG and stack wgrads into symmetric RS pool
%% beat: mechanism
![Quest 2 step 1: pack owned BF16 or MXFP8 rowwise/colwise parts on plain CUDA](figures/d1_13_q2_mech_s1.png){full}
--
![Quest 2 step 2: single all_gather_into_tensor and _foreach_copy_ populate consumer views](figures/d1_13_q2_mech_s2.png){full}
--
![Quest 2 step 3: stack grads into symmetric_wgrad_pool for one RS and event-guarded free](figures/d1_13_q2_mech_s3.png){full}
<!-- notes: 看三步通信机制。第一步，前向或反向触发 all_gather 时，系统把本卡拥有的专家数据（BF16 直接取张量，MXFP8 前向取 rowwise_data 与 scale_inv，反向取 columnwise）通过 torch.cat 写入普通 CUDA 暂存槽。第二步，发起一次 all_gather_into_tensor，再拆片并用 _foreach_copy_ 写入消费视图，总通信字节数与 row_shard 完全一致。第三步，反向梯度阶段将全部分片梯度 torch.stack 进 symmetric_wgrad_pool（开启 --gtp-expert-remat-nccl-ub 时），执行一次 reduce_scatter_tensor（或 FP32 累加 A2A）只将归约结果拷回各自 owner，并附带 cuda.Event 异步归还池缓冲。 -->

# ❸ Without placement metadata, Muon and DCP assume row shards
%% beat: quest
![Quest 3 problem: Muon checks is_gtp_weight_remat and DCP expects axis-0 sharding](figures/d1_14a_q3_problem.png){full}
<!-- notes: 来看挑战三的问题根源。在旧代码中，Muon 优化器仅通过 is_gtp_weight_remat 标签来判定是否需要执行跨卡 all-to-all 汇聚；如果不区分存储方式，Muon 仍会尝试对已完整持有的矩阵发通信，甚至在遇到 (0, n) 空占位符时报错。同样在分布式检查点 DCP 保存与恢复时，原有键名与偏移生成逻辑默认第 0 维已被 EGTP 切分，无法直接对接 whole_matrix 与 row_shard 之间的双向互转。 -->

# ❸ Placement capability flags remove Muon A2A and unify DCP
%% beat: mechanism
![Quest 3 step 1: shards_param_dim0=False makes Muon run local Newton-Schulz with zero A2A](figures/d1_14_q3_mech_s1.png){full}
--
![Quest 3 step 2: owners save under row_shard global keys for bidirectional DCP resume](figures/d1_14_q3_mech_s2.png){full}
<!-- notes: 挑战三靠声明式契约一举打通优化器与检查点。第一步，WholeMatrixPlacement 将 shards_param_dim0 设为 False，使 _gtp_attach_attrs 把 gtp_remat_size 置为 1，同时 is_gtp_row_sharded(p) 返回 False；于是 TensorParallelMuon 与 LayerShardedMuon 无需任何 is_whole_matrix 分支判断，就自动跳过 GTP 汇聚直接本地运行 Newton-Schulz。第二步，在分布式检查点保存时，非归属卡的空分片直接略过，归属卡则按与 row_shard 相同的全局张量键与偏移写入，实现 whole_matrix 与 row_shard 间双向无损断点续训。 -->

# Putting it together: zero-comm Muon on Rank 0 step timeline
%% beat: together
![Timeline: Packed AG overlaps Fwd, Stacked Symm RS overlaps Bwd, Local NS runs with zero A2A](figures/d1_15_together.png){full}
<!-- notes: 把三项机制串联在 Rank 0 的单步时间轴上：前向开始前，挑战二将本卡持有的 E0、E1（与其余卡的 E2..E7）通过一次打包 All-Gather 组装完毕；反向过程中所有梯度经 Stacked Symm RS 精准归约回各自的归属卡（Rank 0 收回完整的 E0、E1 梯度）；紧接着进入优化器阶段，由于挑战一与挑战三的协同，Rank 0 本地就已坐拥完整权重、梯度、FP32 主权重与动量，直接执行零通信 Polar-Express Newton-Schulz 更新。 -->

# Evaluation setup on 256-512 NVIDIA GB300 GPUs
%% beat: eval_setup
- **Cluster**: `NT4-Ultra` (`55L`, `512E`, `H=10,240`, `8K` seq, MXFP8), `256-512x GB300`
- **Setup**: `EP64`, `16-step` Muon, Expert-UB Off/On, steps `21-60` median
- **Questions**:
  - Q1: Throughput & optimizer speedup vs `row_shard`? (❶❷❸)
  - Q2: Peak reserved HBM reduction across scales? (❶❷)
  - Q3: Loss/gradient parity and scope limits? (❶❸)
<!-- notes: 来看 PR #10939 的工业级测试平台：在 256 到 512 张 NVIDIA GB300 GPU 上训练 55 层、512 专家的 NT4-Ultra 模型，隐藏层 10240、8K 序列长度、原生 MXFP8 精度、EP64 并行与 16 步 Polar-Express Muon 优化器。围绕吞吐加速、显存下降与数值等价/边界三个问题展开评测。 -->

# ❶❷❸ Cuts optimizer 23.1% and lifts throughput +8.7%
%% beat: result
![Throughput comparison on 256-512 GB300 GPUs: whole_matrix gains +8.7% at 256G and +5.1% at 512G](figures/d1_chart_perf.png){right 55%}
- `256G (EGTP4)` UB-Off: `855.2 -> 929.6` TFLOP/s/GPU (**+8.7%**)
- `256G (EGTP4)` UB-On: `847.9 -> 909.4` TFLOP/s/GPU (**+7.2%**)
- `512G (EGTP8)`: `+5.1%` UB-Off / `+4.4%` UB-On (`1,027.6` peak)
> Takeaway: Eliminating Muon A2A yields +3.1% to +8.7% end-to-end throughput.
<!-- notes: 柱状图展示了四个核心规模配置下的端到端算力对比（数据来自 PR 报告的 pre-refactor 生产实测）。在 256 卡 EP64 EGTP4 配置下，关闭 Expert-UB 时吞吐从 855.2 提升到 929.6 TFLOP/s/GPU（+8.7%），开启 UB 时提升 +7.2%。扩展到 512 卡 EGTP8 与 EGTP4 DP2 后依然稳定保持 +2.1% 到 +5.1% 的端到端增益。 -->

# ❶❷ Drops optimizer time 23.2% and peak HBM by 51.5 GiB
%% beat: result
![Optimizer step time and Rank-0 peak reserved HBM across 256-512 GB300s](figures/d1_chart_mem.png){full}
> Takeaway: Peak reserved HBM drops 49.3-51.5 GiB (-23%) at 256G and 24-26 GiB (-15%) at 512G.
<!-- notes: 这组双面板对比揭示了收益来源。左图显示优化器耗时在 256 卡上从 935.5 ms 降至 719.8 ms（-23.1%，UB-On 达 -23.2%），在 512 卡上下降 13.4% 至 18.6%。右图显示 Rank 0 峰值保留显存在 256 卡上大降 51.5 GiB（216.6 降至 165.1 GiB，-23.8%），在 512 卡上也稳降 24.0 到 26.1 GiB（约 -15%）。 -->

# ❶❸ Exact parity, convergence check, and scope boundaries
%% beat: limits
- **Parity**: `126,720/126,720` step-1 blocks match; `100/100` steps `0.000%` diff; `2,500` steps (`5.24B` tok) `+0.034%`
- **Refactor check**: 256-GB300 ABBA check matched across all 4 arms (`-0.525%` to `+0.048%`; table is pre-refactor)
- **Limits**: `TP=ETP=PP=CP=1`, eager only, BF16 / native MXFP8 (`no NVFP4`), `E % (EP*EGTP) == 0`
<!-- notes: 数值对齐与评测边界同样严谨。首先，第一步全部 126,720 个预裁剪梯度块完全一致，统一全局梯度范数顺序后 100 步损失差为 0.000%；2500 步（52.4 亿 token）真数据训练零 NaN，末 250 步均值仅差 +0.034%。其次需诚实说明评测边界：前述 256-512 卡吞吐与显存表来自重构前生产测量，而重构合入后在 256 GB300 上做的是 ABBA 上游集成回归校对（四组间计时与显存一致性在 -0.525% 至 +0.048%）；此外当前仅支持 TP=ETP=PP=CP=1、Eager 模式与 BF16/原生 MXFP8。 -->

# Summary
%% beat: summary
- **Pain -> Insight**: `row_shard` stalls Muon (`935.5 ms`); expert-axis ownership keeps experts whole locally
- **❶ Owner Init**: One A2A keeps RNG parity; `(0, n)` stubs skipped
- **❷ Collectives**: Plain-CUDA packed AG + stacked symm RS (`~3 ms` copy)
- **❸ Local Muon & DCP**: **+8.7%** TFLOP/s, **-23.1%** opt time, **-51.5 GiB** HBM (`256 GB300s`)
%% qr: https://github.com/NVIDIA/Megatron-LM/pull/10939
<!-- notes: 总结全篇：针对 EGTP 行切分导致 Muon 频繁全交换引发的 935.5 毫秒优化器耗时与 216.6 GiB 显存峰值，Megatron-LM PR #10939 提出沿专家轴划分完整矩阵所有权的 whole_matrix 放置策略。通过一次初始化重排、普通显存打包 AG 加对称池堆叠 RS、以及零通信本地 Newton-Schulz 与双向 DCP，在 256 张 GB300 上实测实现 +8.7% 吞吐提升、-23.1% 优化器耗时与 -51.5 GiB 峰值显存节省。 -->
