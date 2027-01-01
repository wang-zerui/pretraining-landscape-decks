---
title: "ORBIT: Exact Symmetry Reduction for Simulation"
subtitle: "Fast, Lean 4-Verified Reduction for Distributed Training Simulation"
authors: "Zhan Song, Bahar Asgari, Cunxi Yu"
affiliations: "University of Maryland, College Park · NVIDIA Research"
venue: "arXiv:2612.36121v1 (22 Dec 2026) · cs.DC / cs.AR"
url: "github.com/Yu-Maryland/ORBIT"
theme: light
font: FreeSans
accent: "#1F4E79"
problem: "#C00000"
good: "#2E7D32"
page_numbers: true
minutes: 15
---

<!-- story:
plot: P1 silent bug / correctness hazard + P6 missing first-class citizen (symmetry reduction must respect topology, sender direction, and PP closure)
mcguffin: "exact symmetry reduction"
villain: topology-blind 1-rank/stage collapse silently breaks on asymmetric link distances, reversed rings, and open PP boundaries
bar: accelerate distributed training simulation (32..32,768 ranks) by ~100x while keeping finish times and logged event streams 100% exact
pain: naive 1-rank/stage is 22.5%-82.0% too long on 13/21 128-rank tori, wrong in all 187/664 asymmetric comparisons (up to 6,722% on 2048x2), and picks a 31% slower torus in 32,768-rank DSE
suitors: Full ASTRA-sim (dies: 379.55 s and 1,286 MB at 8,192 ranks; 4,078 MB at 4,096 sum-of-hops), Naive 1-rank/stage (dies: 13/21 tori wrong by 22.5%-82.0%, max 6,722%; mis-picks 32K DSE by 31%), Manual representative picking (dies: DP reflection breaks all 16 kept ranks; dropping PP peer makes rank 0 50.2% too early)
dark: keep every rank and DSE stalls at hundreds of seconds and GBs per run; collapse blindly to 1 rank/stage and DSE silently picks the wrong cluster topology
turn: collective-schedule symmetries form a group G acting on topology (D, C), peer maps, and PP closure; under A1-A6 every dropped sender matches its orbit rep, so Eq. (6) replays exact arrival times
tags: ❶ Partition into symmetry orbits  ❷ Verify assumptions A1-A6  ❸ Replay dropped sends via Eq. (6)
release: 664/664 exact vs full ASTRA-sim; 92x faster 468-design 4,096-rank DSE (256x median per-design excl. trace, 72.8x median RAM); 32K DSE finds 76.2 ms winner vs naive 100.1 ms
url: https://github.com/Yu-Maryland/ORBIT
-->

# Cluster DSE forces a bad speed-vs-exactness tradeoff
%% beat: hook
![Cluster DSE sweep forcing tradeoff between slow full simulation and broken 1-rank-per-stage collapse](figures/ob_01_hook.png){right 55%}
- Simulating 32..32,768 ranks across tori and `(tp, pp, dp)` explodes
- Full ASTRA-sim runs take hundreds of seconds and GBs per design
- Naive 1-rank/stage collapse silently breaks on rings and tori
<!-- notes: 先看问题背景。左侧蓝色框是典型的分布式训练设计空间探索（DSE）：需要在 32 到 32,768 个 rank、多种 2D/3D torus 拓扑和 (tp, pp, dp) 并行组合上做评估。下面分成两条死路：左边灰色框是全量仿真，准确但慢且吃内存；右边红色框是按流水线 stage 强行折叠成 1 个 rank，虽然快但在 ring 和 torus 上会出错。我们要的是底部的绿色目标：既快，又保证事件流完全精确。 -->

# Naive 1-rank/stage errs up to 6,722% on tori
%% beat: stakes
%% big: 6,722%
%% sub: max naive error vs full ASTRA-sim on 2048x2 torus (13/21 128-rank tori are 22.5%-82.0% too long)
%% source: 664 comparisons, 32..32,768 ranks, ring/direct/HD (arXiv:2612.36121v1, Fig. 1 & Sec. 4)
<!-- notes: 盲目折叠的代价远比想象中严重。在 664 组（32 到 32,768 个 rank）对比中，只要拓扑不满足 1 rank/stage 的对称性，naive 方法就全军覆没——在 2048x2 torus 上由于 DP 回环边长达 1,023 跳，误差高达 6,722%。即便在普通的 128-rank torus 集合里，21 种拓扑中也有 13 种被高估了 22.5% 到 82.0%。 -->

# Running example: pp=2, 4 ranks per stage on a ring
%% beat: background
![Running example: Stage 0 (ranks 0..3) and Stage 1 (ranks 4..7) with ring all-reduce and PP sends](figures/ob_02_bg_toy.png){full}
<!-- notes: 这是贯穿报告的运行示例：两阶段流水线（pp=2），每个 stage 含 4 个 rank。上方蓝色框是 Stage 0（rank 0 到 3），下方橙色框是 Stage 1（rank 4 到 7）。蓝色实线是 stage 内的 ring all-reduce 通信，其中回环边 3->0 的跳数记为 D；黄色虚线是跨 stage 的点对点 PP 消息（0->4、1->5 等）。绿色圆圈标记 naive 方案保留的代表 rank 0 和 rank 4。 -->

# One long closing edge makes naive send timing wrong
%% beat: background
![Comparison of symmetric 4-node ring (D=1, exact) vs 4 adjacent nodes of 8-node ring (D=3, synth 6 vs actual 4)](figures/ob_03_bg_rings.png){full}
<!-- notes: 用运行示例对比就能看清病根。左侧绿色面板 (a) 是完整的 4 节点环：每条边都是 D=1 跳，rank 3 在 t=0,1,2 发送，rank 0 误以为也是 t=0,1,2，误打误撞完全一致，3 阶段在 3 跳完成。右侧红色面板 (b) 把同样的 4 个 rank 放在 8 节点环上相邻：回环边 3->0 变成 D=3 跳！rank 3 实际仍在 t=0,1,2 发送，但只看到自己的 rank 0 会推算 t=0,3,6，合成 3+3=6 跳而非实际 4 跳，3 阶段误差滚到 9 跳对 5 跳。 -->

# Suitor 1: full simulation stays exact but stalls DSE
%% beat: suitor
![Full ASTRA-sim simulating 8,192 event queues and trace copies: 379.55 s and 1,286 MB](figures/ob_04_suitor_full.png){right 55%}
- Tracks all `N` event queues and per-rank workload traces
- Default 8,192-rank run: **379.55 s** and **1,286 MB**
- Sum-of-hops 4,096-rank run: **4,078 MB** RAM per design
<!-- notes: 第一个候选方案是直接运行全量 ASTRA-sim 仿真。如图，8,192 个 rank 的所有事件队列与 trace 副本全部常驻内存。虽然结果 100% 精确，但单次默认 8,192-rank 仿真就要 379.55 秒、占用 1,286 MB 内存；sum-of-hops 规则下 4,096-rank 单次内存更飙到 4,078 MB，根本无法支撑数百种架构的 DSE 扫描。 -->

# Suitor 2: naive 1-rank/stage breaks 187/187 asymmetric cases
%% beat: suitor
![Naive stage collapse keeps only r0 and r4, failing on 13/21 tori and all 187 asymmetric cases](figures/ob_05_suitor_naive.png){right 55%}
- Keeps one rank per pipeline stage regardless of topology
- Wrong on `13/21` 128-rank tori (`22.5%-82.0%` too long)
- Fails **every** `187/187` asymmetric comparison (`max 6,722%`)
<!-- notes: 第二个候选方案是工业界常见的 naive 折叠：每个流水线 stage 只留一个 rank（r0 和 r4）。但它完全无视网络拓扑差异。只要不同边的跳数 D 不同，代表 rank 推算出的发送时刻就会失真：在 21 个 128-rank torus 上有 13 个偏长 22.5% 到 82.0%；在 664 组对比中，只要真正需要 >1 rank/stage（187 组），它错掉了全部 187 组，最高误差 6,722%。 -->

# Suitor 3: manual picking lacks checks and breaks quietly
%% beat: suitor
![Comparison table: Full Sim (1x, exact), 1-Rank/Stage (wrong), Manual Picking (fragile, unchecked), ORBIT (92x, exact, A1-A6)](figures/ob_06_suitor_manual.png){right 55%}
- Hand-picking reps misses reversed rings or PP peers
- Gives no runtime check when a trace breaks symmetry
- Only `ORBIT` combines speed, exactness, and `A1-A6` checks
<!-- notes: 第三种做法是靠工程师手动挑选代表节点。对照表中可以看到：全量仿真太慢；naive 折叠既不准确也不做校验；人工挑点看似灵活，但一旦遇到 DP 维度反转或者漏掉某个跨 stage 的 PP 邻居，结果会静默失效，且没有任何校验机制。只有最后一行 ORBIT 同时做到高加速、完全精确与 A1-A6 自动检验。 -->

# Villain: stage-only collapse hides three silent hazards
%% beat: villain
![Three silent failure modes: asymmetric hops (2048x2: 1,023 hops), reversed ring (breaks all 16 ranks), open PP boundary (50.2% too early)](figures/ob_07_villain.png){full}
> The bug is not ASTRA-sim: ==stage-only collapse== drops topology hops, ring orientation, and PP peer closure
<!-- notes: 结构性反派是“仅按流水线 stage 折叠”的粗糙抽象，它会触发三个静默故障。左侧红色框是不对称跳数（例如 2048x2 torus 回环边长达 1,023 跳）；中间框是方向反转或顺序错位（在 32x2 torus 上做 DP 镜像翻转会破坏全部 16 个保留 rank 的事件流）；右侧框是未闭合的 PP 边界（在 32 节点交换机上漏掉 PP 邻居会让 rank 0 提前 50.2% 结束）。 -->

# Dilemma: wait hours per sweep or trust a wrong winner
%% beat: dark
![Two-horned dilemma: (a) keep all N ranks so DSE stalls vs (b) collapse to 1/stage so 32K DSE picks 31% slower torus](figures/ob_08_dark_dilemma.png){full}
<!-- notes: 我们由此陷入两难。左侧灰色面板 (a)：保留全部 8,192 或 32,768 个 rank，虽然精确，但每次评估耗时数百秒、耗费数 GB 内存，DSE 直接卡死。右侧红色面板 (b)：盲目缩成每个 stage 一个 rank，结果看似飞快，却在 32,768-rank 的拓扑选型中把最优设计高估并错选了一个慢 31% 的 torus！能否只保留真正不同的节点？ -->

# Fact: naive is wrong on 13/21 tori and all 187 asymmetric runs
%% beat: observation
![(a) 21 128-rank tori breakdown: 8 exact vs 13 too long by 22.5%-82.0%; (b) 664 comparisons: ORBIT 664/664 vs naive 187/187 wrong](figures/ob_chart_naive_err.png){full}
<!-- notes: 图表汇总了最关键的实测证据。左图 (a) 是 128-rank、21 个 torus（dp=16, tp=4, pp=2）的 Fig. 1 统计：naive 仅在 8 个上精确，另外 13 个均偏长 22.5% 到 82.0%（标定刻度包括 22.5%、38.0%、56.2%、71.4%、82.0%）。右图 (b) 汇总 32 到 32,768 rank 的 664 组对比：ORBIT 全部 664/664 精确，而 naive 在需要多代表的 187 组上全部出错，最高误差达 6,722%。 -->

# Insight: quotient by exact symmetry, not pipeline stage
%% beat: insight
![Before: assume uniform stage vs ORBIT: group G preserving D, C, schedules, and PP closure gives 1 rep per orbit](figures/ob_09_insight.png){full}
> ==Exact symmetry reduction==: keep one rank per orbit of group `G` that preserves `(D, C)`, peer maps, and PP closure
<!-- notes: 核心洞察把“按 stage 折叠”升级为“按精确对称群求商”。左侧红框的旧假设认为“同 stage 即同行为”，忽略了拓扑跳数和邻居差异。右侧绿框是 ORBIT 的思路：找出同时保持链路距离 D、开销 C、集合通信邻居关系和 PP 闭合性的自同构群 G；同一轨道（orbit）里的所有节点拥有完全相同的发送时间表，每条轨道只留一个代表就能精确还原全系统。 -->

# Architecture: find orbits, check A1-A6, replay Eq. (6)
%% beat: overview
![ORBIT 3-stage pipeline: Inputs -> 1 Group & Orbits -> 2 Check A1-A6 -> 3 Synthesize & Sim, Lean 4 verified](figures/ob_10_overview.png){full}
<!-- notes: 这是 ORBIT 的整体流水线。左侧灰色框输入拓扑 (D, C)、TP/PP/DP 与通信算法（ring/HD）以及工作负载 trace。经过三个带编号模块：❶ 蓝色模块搜索保持距离、开销与 PP 闭合的对称群并划分轨道（例如 16x8 torus 保留 8 个 rank）；❷ 黄色模块检验假设 A1-A6（支持模板校验或全 trace 校验，不满足就退回）；❸ 绿色模块仅仿真代表节点，并用 Eq. (6) 重放被丢弃发送方的到达时刻。底部标注 Theorem 1、Eq. (6) 和 A2 已在 Lean 4 机械化证明。 -->

# ❶ 16x8 torus needs 8 ranks, not 2
%% beat: quest
![16x8 torus grid showing 8 distinct orbit representatives (r0..r7) where naive keeps only 2](figures/ob_11_q1_problem.png){right 55%}
- Stage-only logic assumes all 64 ranks in a stage match
- A `16x8` torus splits each stage into `4` distinct orbits
- Naive drops `6` essential representatives (`2` kept vs **8**)
<!-- notes: 进入第一个机制 ❶：为什么需要比 stage 更细的轨道划分？右侧展示论文中的 16x8 torus 例子。由于二维环面在不同维度上的拓扑结构与集体通信跨度不同，整个集群实际需要 2x4 = 8 个不同的代表节点（绿色圆圈 r0..r7）才能完整覆盖所有发送行为；而 naive 只保留了 2 个，漏掉了 6 个关键位置。 -->

# ❶ Group shifts plus PP closure carve exact orbits
%% beat: mechanism
![ORBIT orbit build 1: valid shifts preserving D, C, and ring direction](figures/ob_12_q1_mech_s1.png){full}
--
![ORBIT orbit build 2: PP closure Eq. (4) pulls in peer orbits](figures/ob_12_q1_mech_s2.png){full}
--
![ORBIT orbit build 3: exact partition across 21 tori (2, 8, or 32 ranks)](figures/ob_12_q1_mech_s3.png){full}
<!-- notes: 分三步看轨道划分。第一步（蓝框）：只保留同时保持距离 D 和开销 C 且不反转环方向的群变换 g。第二步（黄框）：执行 Eq. (4) 的流水线闭合——如果保留了节点 0 且它与节点 4 存在 PP 通信，就必须把节点 4 所在的轨道也纳入保留集（确保 A5）。第三步（绿框）：得到 128-rank 21 个 torus 的精确划分——8 个只需 2 rank，10 个需 8 rank，3 个需 32 rank。 -->

# ❷ Exactness needs six conditions (A1-A6)
%% beat: quest
![Table I showing A1 receive completion (S), A2 sender symmetry (check), A3 equivariance (S), A4 phase align (S+check), A5 PP closure (check), A6 isolation (S)](figures/ob_13_q2_problem.png){right 55%}
- **Checked** by ORBIT: `A2` sender symmetry, `A4` align, `A5` closure
- **Structural** (`S`): `A1` recv, `A3` tie-break, `A6` isolation
- Marking `A6` explicitly exposes congestion boundaries
<!-- notes: 第二个机制 ❷ 是可验证的精确性契约（论文表 I）。表格列出全部 6 条充分条件：其中 A2（发送方对称，禁止反转）、A4（阶段对齐）和 A5（PP 闭合 Eq. 4）由 ORBIT 运行时自动检查；A1（接收完成语义）、A3（含本地 tie-break 的等变性）和 A6（无拥塞隔离，D/C 与流量无关）属于后端结构前提。把 A6 显式摆出来，恰恰划清了拥塞场景的失效边界。 -->

# ❷ Breaking A2 or A5 breaks streams; checks catch it
%% beat: mechanism
![Ablation build 1: breaking A2 via DP reflection flips ring and breaks all 16 kept ranks](figures/ob_14_q2_mech_s1.png){full}
--
![Ablation build 2: breaking A5 by dropping PP peer finishes rank 0 50.2% too early](figures/ob_14_q2_mech_s2.png){full}
--
![Ablation build 3: ORBIT offers 0.06 s template check vs exact all-trace check](figures/ob_14_q2_mech_s3.png){full}
<!-- notes: 用论文的两个消融实验验证这些条件缺一不可。第一步（左红框）：在 32x2 torus 上做 DP 镜像翻转 x_k -> 15-x_k，破坏 A2 并反转环方向，结果全部 16 个保留 rank 的事件流都错了。第二步（中红框）：在 32 节点交换机上故意漏掉 PP 邻居，破坏 A5，rank 0 竟提前 50.2% 结束。第三步（右绿框）：ORBIT 提供两种自动校验——默认规则用 0.06 秒的模板校验，各 rank trace 不同时（如 sum-of-hops）则启用全 trace 校验。 -->

# ❸ Dropped senders cannot be guessed from one edge D
%% beat: quest
![Dropped sender rank 3 sending to kept rank 0 over closing edge: naive uses wrong D(3,0) to guess send timing](figures/ob_15_q3_problem.png){right 55%}
- In reduced simulation, dropped rank `3` never runs
- Kept rank `0` still waits on messages arriving from `3`
- Guessing `3`'s send clock from `D(3,0)` fails on asymmetric rings
<!-- notes: 进入第三个机制 ❸：在只仿真少数代表节点时，怎么精确知道被删掉的发送方何时发出消息？如图中黄色节点 3 被删掉，没有运行事件队列，但绿色节点 0 仍然必须等待 3 沿着顶部虚线发来的消息。如果像 naive 那样用 3->0 的跳数去反推 3 的发送时钟，在非对称环上立刻就会算错。 -->

# ❸ Eq. (6) replays dropped senders exactly
%% beat: mechanism
![Replay build 1: map dropped sender s to simulated representative s_rep via G](figures/ob_16_q3_mech_s1.png){full}
--
![Replay build 2: synthesize arrive_t(s->r) = send_t(s_rep) + D(s,r) + C via Eq. (6)](figures/ob_16_q3_mech_s2.png){full}
--
![Replay build 3: Theorem 1 exact 664/664 verified in Lean 4 abstract model](figures/ob_16_q3_mech_s3.png){full}
<!-- notes: ORBIT 的重放机制分三步走。第一步（蓝框）：在对称群 G 里为被删除的发送方 s 找到它对应的模拟代表 s_rep（满足 s = g(s_rep)，例如在 4-in-8 环里 s=3 映射到已仿真的 s_rep=0）。第二步（黄框）：应用 Eq. (6)——根据 A2 和 A3，s 与 s_rep 在完全相同的时刻发出消息，所以只需把 s_rep 的真实发送时刻加上 D(s,r)+C 就得到到达时刻。第三步（绿框）：Theorem 1、Eq. (6) 与 A2 均已在 Lean 4 形式化证明（抽象模型，不含 ASTRA-sim C++ 队列）。 -->

# ❸ Trace generation becomes the floor after 83x collapse
%% beat: mechanism
![Time breakdown on 8,192 -> 2 default run: full 379.55 s (sim 351 s, trace 25.8 s) vs ORBIT 4.59 s (trace 4.3 s, check 0.06 s, sim 0.03 s)](figures/ob_17_q3_breakdown.png){right 55%}
- Full `8,192`-rank sim: `351 s` sim + `25.8 s` trace (`379.55 s`)
- ORBIT `2`-rank run: `0.03 s` sim + `0.06 s` check + `4.3 s` trace
- Remaining floor (`94%`, derived) is **trace generation**, not sim
<!-- notes: 看 8,192 折叠到 2 个 rank 的耗时拆解，就能明白加速上限在哪。上方条形是全量仿真 379.55 秒，几乎全耗在红色 sim（351 秒）上，trace 生成仅 25.8 秒。下方 ORBIT 把 sim 压到仅 0.03 秒、校验仅 0.06 秒，总时间降至 4.59 秒（83 倍加速）——此时绿色 trace 生成（4.3 秒，占比约 94%，衍生值）反而成了新瓶颈。 -->

# Putting it together: exact 92x DSE from three stages
%% beat: together
![Summary of ORBIT 3-stage pipeline: 465/468 reduced, 0.06 s check, 664/664 exact, 92x faster DSE, 72.8x median RAM, 32K winner 76.2 ms](figures/ob_18_together.png){full}
<!-- notes: 把三个机制串起来看整体收益。❶ 蓝框按拓扑与 PP 闭合求轨道（默认规则下 468 个 4,096-rank 设计里缩减了 465 个）；❷ 黄框用 0.06 秒校验 A1-A6 并显式标注 A6 拥塞边界；❸ 绿框通过 Eq. (6) 重放被删除发送方的时刻，取得 664/664 全精确并与 Lean 4 证明对齐。最终带来 92 倍 DSE 总加速、72.8 倍中位内存节省，并在 32,768-rank 选型中准确找出 76.2 ms 的最优拓扑。 -->

# Table II: 83x faster and 9.39x less RAM at 8,192 ranks
%% beat: result
![Table II exact wall time and peak memory on AMD EPYC 9334 across 8,192->2 (83x, 9.39x*), 4,096->256 (3.40x, 4.05x*), and 1,024->1,024 (0.89x, +12.2%*)](figures/ob_chart_table2.png){full}
<!-- notes: 论文表 II 给出了 AMD EPYC 9334 上 3 次重复实验的均值（离散度在 12.1% 以内）。左图时间：默认规则 8,192->2 从 379.55 s 降到 4.59 s（83 倍）；sum-of-hops 4,096->256 从 109.78 s 降到 32.31 s（3.40 倍）；当无法缩减时（1,024->1,024），因校验开销略升到 17.29 s（0.89 倍，+12.2% 衍生）。右图内存同步下降：8,192->2 从 1,286 降至 137 MB（9.39 倍，衍生），4,096->256 从 4,078 降至 1,007 MB（4.05 倍，衍生）。 -->

# 468-design DSE: 92x total speedup and 72.8x less RAM
%% beat: result
![Fig. 3 retained-rank histogram across 468 4,096-rank designs: default reduces 465/468 (244 at 1-2 ranks), sum-of-hops reduces 324/468](figures/ob_chart_fig3.png){full}
<!-- notes: 图 3 在 468 个 4,096-rank 设计（26 种拓扑 x 9 种 tp/pp x ring/HD）上统计了保留节点数。蓝色柱是默认规则：244 个缩到 1-2 个 rank、188 个缩到 4-64 个、33 个缩到 256-1,024 个，仅 3 个无法缩减（465/468 缩减，所有 HD 都缩到每 stage 1 个，ring 中位数为 8）。整体工作流提速 92 倍（不含 trace 生成的中位单设计加速达 256 倍），中位内存节省 72.8 倍。橙色柱是 sum-of-hops：仍可缩减 324/468（全部 234 个 HD + 90/234 个 ring）。 -->

# 32K DSE saves 31%; congestion breaks rings (A6)
%% beat: result
![(a) 32,768-rank DSE picks 32x32x32 (76.2 ms) while naive overestimates +34% and picks 64x32x16 (100.1 ms, +31% slower); (b) congestion backend: FC 19/19 exact, Switch 15/80 wrong (max 12.5%), Ring 58/58 wrong (max 76.1%)](figures/ob_chart_dse_congestion.png){full}
<!-- notes: 最后看选型价值与明确边界。左图 (a) 是 32,768-rank（56 个设计）的 DSE：全量与 ORBIT 一致选出 32x32x32 torus（tp=16, pp=2，76.2 ms）；而 naive 把它高估了 34%（衍生约 102.1 ms），错选了 64x32x16（tp=16, pp=4，100.1 ms，慢 31%）。右图 (b) 验证 A6 边界：换用 1D 拥塞感知后端后，全连接 19/19 仍精确，但交换机 15/80 出错（最高 12.5%），环网 58/58 全部出错（最高 76.1%）。 -->

# Limits: congestion, heterogeneous ranks, and ASTRA-sim
%% beat: overhead
- **Congestion (A6)**: `58/58` rings (`76.1%`) & `15/80` switches (`12.5%`) fail
- **Asymmetric traces**: `sum-of-hops` leaves `144/468` unreduced (`+12.2%`*)
- **Proof scope**: Lean 4 covers abstract model, not C++ queue
- **Platform**: single-node CPU sim (`EPYC 9334`); no GPU replay
<!-- notes: 坦诚列出 ORBIT 的边界条件：第一，当开启拥塞感知路由违背 A6 时，环网 58/58 全部失真，交换机 15/80 失真；第二，如果不同 rank 的计算或通信 trace 不对称（如 sum-of-hops），可缩减设计数从 465/468 降到 324/468，最坏无缩减时多出 12.2% 校验耗时（衍生）；第三，Lean 4 只证明抽象模型，未覆盖 ASTRA-sim 的 C++ 队列实现；第四，评估限于 CPU 解析型仿真，不含实机 GPU 或 MoE 动态负载。 -->

# Summary: ORBIT delivers 92x faster, exact training DSE
%% beat: summary
- **Pain**: naive errs up to **6,722%**; mis-picks `32K` DSE (`+31%`)
- **Idea**: quotient by exact group `G` + Eq. (6) replay (`A1-A6`)
- **Impact**: **664/664** exact · **92x** DSE · **72.8x** median RAM
- **Limits**: `A6` congestion breaks rings (`58/58`); CPU sim only
- `github.com/Yu-Maryland/ORBIT` · `arXiv:2612.36121v1`
<!-- notes: 总结全篇：ORBIT 把分布式训练仿真加速从“盲目按 stage 折叠”推进到“可验证的精确对称群求商”。通过轨道划分、A1-A6 契约校验和 Eq. (6) 发送重放，它在 664 组对比中实现 100% 精确，将 4,096-rank 468 设计 DSE 提速 92 倍并节省 72.8 倍中位内存，避免 32K 选型错选慢 31% 的拓扑。代码与 Lean 4 证明已开源。 -->
