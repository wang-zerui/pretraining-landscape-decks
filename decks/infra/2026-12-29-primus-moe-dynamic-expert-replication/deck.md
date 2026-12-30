---
title: "Dynamic MoE Expert Replication for Turbo DeepEP & AlltoAll"
authors: "Pretraining Infra Survey (Source: AMD-AGI/Primus PR #1508)"
affiliations: "Primus · Megatron-Core · MI355X EP16 & EP64 Emulation"
venue: "Industrial Pretraining Infra Landscape (2026)"
url: "github.com/AMD-AGI/Primus/pull/1508"
theme: light
font: FreeSans
accent: "#1F4E79"
problem: "#C00000"
good: "#2E7D32"
page_numbers: true
minutes: 12
---

<!-- story:
plot: P2 unnoticed fact (+ P1 indictment of rigid 1-to-1 EP ownership)
mcguffin: "bounded-slot dynamic expert replication"
villain: rigid 1-to-1 logical-to-physical expert binding paired with isolated DDP and PP hooks
bar: saturate MI355X MoE grouped GEMMs within <=4 replica slots/GPU without breaking DDP/PP gradients
pain: 2069.5 ms/step (2.6x slowdown vs balanced) at 7.8x EP64 skew and 1119.5 ms/step on 2x8 MI355X EP16
suitors: offline/static placement (dies: misses step-to-step routing skew; 1119.5 ms/step on DeepEP), full local-expert mirror (MoonEP, dies: needs 32 slots/GPU = 327 GB > 288 GB MI355X HBM on 58-layer V3)
dark: keeping 1-to-1 ownership stalls all ranks on one hot GPU, while 32-slot full mirroring OOMs 288 GB HBM and breaks DDP/PP
turn: 4 replica slots/GPU (40.9 GB on 58-layer V3, 2.8 GB on 4-layer proxy) with quota-searched placement (ultraep) cuts 7.8x skew down to ~1.0x and recovers -11.8% to -48.9% step time (measured on MI355X)
tags: ❶ Plan bounded node-aware replicas online  ❷ Fuse slot GEMMs & defer DDP grad-ready  ❸ Restore PP microbatch slots & sticky plans
release: 987.5 ms/step (-11.8% on 2-node EP16 skewed), 1057.6 ms/step (-48.9% derived at 7.8x EP64 emu), -7.4% to -9.5% on FineWeb-Edu
url: https://github.com/AMD-AGI/Primus/pull/1508
-->

# Hot MoE experts stall every rank on MI355X clusters
%% beat: hook
![MoE all-to-all sends hot E0 surge to EP0 while EP1..EP3 idle at combine](figures/d1_01_hook_moe.png){right 55%}
- MoE pretraining on **MI355X** uses Turbo DeepEP or alltoall
- Skewed routing concentrates tokens on one hot expert (`E0`)
- Under 1-to-1 ownership, **every idle rank waits** on `EP0`

# Skewed routing balloons step time to 2069.5 ms
%% beat: stakes
%% big: 2069.5 ms
%% sub: mean step time at 7.8x EP64 skew (2x8 MI355X, 4-layer Muse Spark proxy, 256 experts)
%% source: AMD-AGI/Primus PR #1508 (DeepEP 32 CUs, NCCL_IB_QPS_PER_CONNECTION=1)

# Running example: 4 EP ranks, 8 experts, 4 replica slots
%% beat: background
![Running example: Node N0 (EP0, EP1) and Node N1 (EP2, EP3) with B=4 replica slots](figures/d1_02_bg_toy.png){full}
<!-- notes: 这是全篇沿用的运行示例。集群跨两个节点 N0 和 N1，共 4 个 EP 进程（EP0 到 EP3），持有 8 个逻辑专家 E0 到 E7，每张卡本地拥有 2 个专家；其中 EP0 上的 E0 是当前微批次的热点专家。每张 GPU 上额外预分配 B=4 个空的副本槽位 S0 到 S3，同节点 N0 内通过高带宽 XGMI 互联，跨节点 N0 到 N1 则经由 RoCE 网卡通信。 -->

# Stock Turbo DeepEP dispatches 1-to-1 to fixed home ranks
%% beat: background
![Stock Turbo DeepEP sends all E0 tokens into EP0 grouped_gemm](figures/d1_03_bg_baseline.png){right 55%}
- Router emits logical top-k IDs (`E0..E7`)
- Dispatcher maps `E0` strictly to home rank `EP0`
- `grouped_gemm(x, weights)` runs overloaded `m_splits[0]`
<!-- notes: 在现有的 Primus Turbo DeepEP 路径中，路由器输出逻辑专家编号 E0 到 E7 后，调度器直接把属于 E0 的全部令牌送往固定归属卡 EP0。随后 EP0 单卡执行一次 grouped_gemm，而 E0 对应的数据块 m_splits[0] 高度膨胀；其余空闲卡即便早早算完自己的专家，也只能在随后的 combine 同步栅栏处干等 EP0。 -->

# Offline placement misses dynamic routing skew on stage
%% beat: suitor
![Suitor 1: offline frozen map leaves step t skew on EP0](figures/d1_04_suitor_static.png){right 55%}
- Offline placement updates expert-to-rank maps slowly
- Real batches shift hot experts step by step (`1.31x..7.8x`)
- !!EP16 still stalls at 1119.5 ms/step!! under skewed routing
<!-- notes: 第一类常规方案是离线重排或静态专家放置。它依赖历史窗口统计把热门专家预先挪到不同卡上，无法跟随当前训练步或微批次的瞬时路由偏移，更不能把单个超热专家拆分成多份并行计算。只要某个微批次里大量令牌涌向 E0，EP0 依然成为全网短板，实测两节点 EP16 仍卡在 1119.5 ms。 -->

# Full local-expert mirroring overflows 288 GB MI355X HBM
%% beat: suitor
![Suitor 2: MoonEP requires L=32 slots/GPU = 327 GB on 58-layer V3](figures/d1_05_suitor_moonep.png){right 55%}
- Exact balance (`moonep`) needs `slots >= L` (`256 / 8 = 32`)
- Each slot stores weight plus `main_grad` (`176 MB/slot/layer`)
- !!327 GB on 58-layer DeepSeek-V3!! exceeds **288 GB HBM**
<!-- notes: 第二类方案是像 MoonEP 那样按单卡本地专家数 L 准备全量副本槽位，实现绝对均值负载均衡。但在 256 专家、EP8 配置下每卡有 32 个本地专家，每个槽位要同时存放权重和 main_grad（DeepSeek-V3 每层每槽约 176 MB）。58 层完整模型算下来每卡光槽位就要吃掉 327 GB 显存，直接超过 MI355X 的 288 GB 总显存上限。 -->

# Villain: rigid 1-to-1 ownership and isolated DDP/PP hooks
%% beat: villain
![Villain: rigid home binding, early DDP grad_ready, and unordered 1F1B slots](figures/d1_06_villain.png){full}
> Neither GEMM nor NCCL is slow: ==rigid home ownership== plus isolated DDP/PP hooks block safe replicas
<!-- notes: 真正卡住系统的结构性根因有三处叠加。第一，逻辑专家与物理卡的 1 对 1 刚性绑定让所有卡等待单点热点；第二，DDP 反向挂钩只在属主权重算完就提前触发 grad_ready，根本等不及副本梯度回传；第三，在 1F1B 流水并行下后续微批次前向会直接覆盖槽位表，令早先微批次反向拿到错误权重。 -->

# Pincer: 1-to-1 ownership stalls while 32-slot mirrors OOM
%% beat: dark
![Dark dilemma: (a) 1-to-1 stalls ranks on EP0 vs (b) 32-slot mirror OOMs HBM](figures/d1_07_dark_dilemma.png){full}
<!-- notes: 这使设计陷入看似无解的两难夹缝。看面板 a，守住 1 对 1 归属虽然不占任何额外显存，但 EP0 承载高达均值 7.8 倍的计算量时全网被迫陪跑；看面板 b，用 32 个副本槽位强行抹平负载，显存又瞬间爆表到 327 GB 并且破坏 DDP 和流水线梯度的正确性。 -->

# Four slots per GPU fit in 40.9 GB and flatten 7.8x skew
%% beat: observation
![Slot HBM (40.9 GB vs 327 GB) and EP64 emulation step time across 2.6x..7.8x skew](figures/d1_chart_memory_skew.png){right 55%}
- `ultraep` with **4 slots** takes **40.9 GB** on 58-layer V3 (`2.8 GB` 4L)
- Cut busiest rank from **7.8x** to flat **~1058 ms/step**
- Captures the tail speedup without 32-slot HBM blow-up
<!-- notes: Primus PR #1508 的实测对比揭示了一个关键转折点。左图可见，改用 4 槽位有界池后，58 层 DeepSeek-V3 每卡显存需求从 327 GB 骤降到 40.9 GB（4 层代理仅 2.8 GB），轻松装进 288 GB 显存；右图更证明，仅靠这 4 个槽位配合配额二分规划，即使在 7.8 倍极端偏斜下仍能把步时压平在 1058 ms 附近。 -->

# Insight: bounded-slot dynamic replication decouples load from home
%% beat: insight
![Before: 1-to-1 home binding on EP0 vs Ours: 4-slot quota-capped replica pool](figures/d1_08_insight.png){full}
> ==Bounded-slot dynamic replication== caps slots at `B=4` while preserving exact logical gradients
<!-- notes: 由此得到核心洞察：无需为全网所有本地专家做镜像，只需在每卡维护 B=4 个有界槽位，每步或按需动态接管过载专家的部分令牌。由于只有少数超热专家主导长尾，4 槽位池既能把 E0 的负载切分到 EP1、EP2 并行运行，又能通过异步回传和延迟就绪保持与无副本完全一致的逻辑梯度。 -->

# Three challenges to make bounded replication production-safe
%% beat: challenges
- ❶ Cap skew without flooding cross-node RoCE links → ==Quota & Node-Aware Planner==
- ❷ Run one fused GEMM and keep async DDP/param overlap → ==2-Segment GEMM & DDP Defer==
- ❸ Keep slot tables exact under 1F1B, ZB, and recompute → ==PP Slot Restore & Sticky Plan==

# Primus dynamic replication spans planner, GEMM, and PP
%% beat: overview
![Overview: Online Replica Planner (1) -> Slot GEMM & DDP Defer (2) -> PP Slot Scheduler (3)](figures/d1_09_overview.png){full}
<!-- notes: 这是 Primus PR #1508 在 Megatron 后端落地的整体架构。首先由在线规划器（挑战一）根据全局路由计数生成节点感知副本表并通过 ReplicaRouter 重映射；接着前反向通过单次两段式分组 GEMM 与异步 P2P 传参传梯度，并配合 DDP 延迟标记（挑战二）；最后由调度器保护流水并行的微批次槽位一致性（挑战三）。 -->

# ❶ Node-blind replication floods inter-node RoCE links
%% beat: quest
![Quest 1 problem: node-blind planner pushes E0 across RoCE to EP2 instead of N0 EP1](figures/d1_10_q1_problem.png){full}
<!-- notes: 先看挑战一：如何在线决定复制谁以及放到哪。每次复制都要把权重推过去并在步末把梯度收回来（DeepSeek-V3 单层单槽达 176 MB）。如果规划器对节点拓扑无感，明明同节点 N0 内的 EP1 就有空闲槽位，却可能把热点 E0 复制到跨节点 N1 的 EP2 上，平白浪费宝贵的跨节点 RoCE 带宽，属主 EP0 的网卡还会承受 k 倍发散流量。 -->

# ❶ Strawman: un-gated splitting or cost-blind balancing fails
%% beat: strawman
![Quest 1 strawmen: un-gated splits pay copy cost for tiny skew vs moonep lacks cost model](figures/d1_11_q1_straw.png){full}
<!-- notes: 这里有两个典型误区。左图不设最小收益和最小行数门槛，遇到轻微偏斜也大动干戈搬运权重，未对齐 Primus-Turbo GEMM 瓦片的碎块计算开销反而压过加速收益；右图直接套用成本无感的均值规划器 moonep，不仅无法给跨节点传输加惩罚权重，还强依赖 L 个槽位导致深层模型显存不足。 -->

# ❶ ultraep binary-searches caps with node-aware cost gates
%% beat: mechanism
![Quest 1 step 1: all_gather route counts identify EP0.E0 overload](figures/d1_12_q1_mech_s1.png){full}
--
![Quest 1 step 2: ultraep binary-searches cap with min_rows, min_gain, and node cost](figures/d1_12_q1_mech_s2.png){full}
--
![Quest 1 step 3: ReplicaRouter splits E0 tokens deterministically without extra comm](figures/d1_12_q1_mech_s3.png){full}
<!-- notes: 来看三步核心规划机制。第一步，所有 EP 卡通过一次 all_gather 汇总完全一致的 R x E 路由计数矩阵。第二步，ultraep 在均值与最大值之间二分搜索最优负载上限，并用 min_rows=1024、min_gain=0.1 和 block 瓦片对齐过滤低收益副本；同时可设置 moe_replica_scope=node 或 cross_node_cost 优先选用同节点 EP1。第三步，每张卡独立算出同一张表，ReplicaRouter 就地按比例拆分令牌，无需额外通信；且路由偏置与辅助损失仍统计在原始逻辑专家上。 -->

# ❷ Split GEMMs and premature DDP hooks corrupt replicas
%% beat: quest
![Quest 2 problem: EP0 DDP hook fires grad_ready before EP1.S0 returns main_grad](figures/d1_13_q2_problem.png){full}
<!-- notes: 进入挑战二：如何高效执行副本计算与梯度聚合。一方面，如果把本地专家和副本槽位拆成两次 GEMM 启动，会增加内核调度开销；另一方面，开启 DDP 梯度归约重叠 overlap_grad_reduce 时，属主 EP0 一算完本地 E0 反向就会立刻触发桶的 grad_ready 信号，此时远在 EP1 槽位 S0 里的副本梯度可能还在 P2P 回传路上，导致梯度漏算或比例出错。 -->

# ❷ Strawman: sync transfers or disabling DDP overlap stalls
%% beat: strawman
![Quest 2 strawmen: sync P2P adds 25-75 ms stall vs disabling DDP overlap loses hiding](figures/d1_14_q2_straw.png){full}
<!-- notes: 若采用朴素回避做法同样代价高昂。左图把权重大推送和梯度回传改成同步等待并拆开两次 GEMM，实测会白白多出 25 到 75 ms 的步时停顿；右图直接关掉 DDP 的梯度重叠或参数预取，则会让整个模型层的通信暴露在关键路径上，得不偿失。 -->

# ❷ 2-segment grouped_gemm + async P2P + DDP deferral
%% beat: mechanism
![Quest 2 step 1: wait param_AG, push async P2P, run 1-launch W+S grouped_gemm](figures/d1_15_q2_mech_s1.png){full}
--
![Quest 2 step 2: replica_ddp suppresses last-MB mark while P2P returns S0 grads](figures/d1_15_q2_mech_s2.png){full}
--
![Quest 2 step 3: step end adds S0 grads in rank order and marks DDP grad_ready](figures/d1_15_q2_mech_s3.png){full}
<!-- notes: Primus 的三步机制把算力和通信严密咬合。第一步，前向先等待分布式优化器的参数 all-gather 落盘，再发异步 P2P 推送热专家权重到空闲槽位，随后单次调用两段式 Turbo grouped_gemm 统一算出前向与 wgrad。第二步，在最后微批次的反向中，replica_ddp 补丁抑制属主卡的提前就绪标记，同时通过异步 P2P 把槽位梯度回传并与层输入 dgrad 重叠。第三步，步末等待回传完成后按源秩顺序累加进属主 main_grad，再统一标记 DDP grad_ready。 -->

# ❸ 1F1B & recompute overwrite slots before earlier backward
%% beat: quest
![Quest 3 problem: MB1 forward reassigns EP1.S0 to E4 before MB0 backward runs](figures/d1_16_q3_problem.png){full}
<!-- notes: 挑战三直面流水并行与重计算场景的竞态风险。在 1F1B 调度下，微批次 MB0 的反向往往滞后于 MB1 的前向。如果每微批次都重规划，MB1 前向可能把 EP1.S0 从 E0 改写为 E4，等 MB0 反向回到该层时槽位权重早已物是人非。此外，Primus 的 pp_warmup 合成热身步也会污染微批次计数和槽位梯度。 -->

# ❸ Placement modes and autograd slot restore keep PP exact
%% beat: mechanism
![Quest 3 step 1: per_step GPU re-split vs per_microbatch sticky replan_above](figures/d1_17_q3_mech_s1.png){full}
--
![Quest 3 step 2: backward autograd identity restores MB0 slot table before GEMM bwd](figures/d1_17_q3_mech_s2.png){full}
<!-- notes: 解决方案分两步收口。第一步，默认 per_step 只在每步第一个微批次规划一次并冻结槽位，后续微批次完全在 GPU 端按原比例重切令牌（零主机同步）；若开启 per_microbatch，则用 replan_above 粘性阈值避免频繁抖动。第二步，在每次专家 GEMM 输出挂载 autograd 恒等算子：反向执行前若槽位表曾被改写，先退回旧槽位梯度并重推该微批次前向的权重，同时强制校验微批次反向顺序并在 pp_warmup 后清零调度状态。 -->

# Putting it together: async push, fused GEMM, and safe drain
%% beat: together
![End-to-end timeline: Plan -> Async Push + MB0..3 -> grouped_gemm + Async Return -> DDP Ready](figures/d1_18_together.png){full}
<!-- notes: 串联三大机制后的完整时间线清晰高效：在步首根据路由计数规划一次并在后台异步推送槽位权重（挑战一）；微批次计算通过 GPU 端比例重切和单次两段式 grouped_gemm 吃满算力，同时流水线反向还原算子守护 1F1B 槽位一致性（挑战三）；末微批次反向借层输入 dgrad 掩盖 P2P 梯度回传，并在步末统一加回 main_grad 触发 DDP 归约（挑战二）。 -->

# Evaluation setup
%% beat: eval_setup
- **Cluster**: `8x` & `2x8 MI355X` (EP8/EP16/EP64-emu, PP2xEP4), `256E top-8`, `seq=4096`
- **Arms**: Turbo DeepEP (`32/80 CUs`), `ultraep` (`4 slots`), `moonep`, FineWeb-Edu & skewed routing
- **Questions**:
  - Q1: Speedup under skew & EP64-emu? (❶❷)
  - Q2: Real FineWeb-Edu & `node` scope gains? (❶)
  - Q3: DDP/PP accuracy & off-mode tax? (❷❸)

# ❶❷ Replication cuts EP16 skewed by 11.8% and EP64-emu by 48.9%
%% beat: result
![EP16 skewed and EP64 emulation across planners](figures/d1_chart_ep_speedup.png){right 55%}
- 2-node EP16 (`QPs=1`): `1119.5 ->` **987.5 ms (-11.8%)**
- EP64-emu `7.8x` skew: `2069.5 ->` **1057.6 ms (-48.9% derived)**
- `ultraep (node)` beats `moonep (node)` (`1057.6` vs `1138.5 ms`)
> Takeaway: `ultraep` halves severe EP64 tail latency using 4 slots/GPU.

# ❶❷❸ Real FineWeb-Edu drops 7.4-9.5% and PP/DDP stay exact
%% beat: result
![FineWeb-Edu real data and PP2xEP4 Primus schedules](figures/d1_chart_pp_real.png){right 55%}
- FineWeb-Edu EP16: **-9.5%** (Job 1) & **-7.4%** (Job 2), `0` cross-node
- `PP2xEP4` (`1f1b`/`interl.`/`ZB`/`ZBV`): **-3.1% to -4.9%**
- Off tax `+0.01%` (`1342.2` vs `1342.0 ms`); DDP overlap **-21.3%**
> Takeaway: Real-data & PP gains hold without accuracy drift or off-mode tax.

# Summary
%% beat: summary
- **Pain → Insight**: `2069.5 ms` tail (`7.8x` skew); 4 slots/GPU fit **40.9 GB** on V3
- **❶ Quota & Node**: `-11.8%` EP16, **-48.9% derived** EP64-emu
- **❷ Fused GEMM & DDP**: `-21.3%` w/ overlap; sync P2P `+25..75 ms`
- **❸ PP Restore & Limits**: `-3.1%..-4.9%` PP; R1-OV `-3%`, `QPs=1` RoCE, 8-node EP64 untested
- **Source**: `github.com/AMD-AGI/Primus/pull/1508`
%% qr: https://github.com/AMD-AGI/Primus/pull/1508
