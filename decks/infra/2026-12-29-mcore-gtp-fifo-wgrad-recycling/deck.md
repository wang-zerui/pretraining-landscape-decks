---
title: "Bounded FIFO Wgrad Finalize Queue & Symmetric Buffer Recycling"
authors: "Pretraining Infra Survey (Source: NVIDIA Megatron-LM PR #7083)"
affiliations: "Megatron-Core · GTP_remat · 256 GB300 GPUs"
venue: "Industrial Pretraining Infra Landscape (2026)"
url: "github.com/NVIDIA/Megatron-LM/pull/7083"
theme: light
font: FreeSans
accent: "#1F4E79"
problem: "#C00000"
good: "#2E7D32"
page_numbers: true
minutes: 12
---

<!-- story:
plot: P2 unnoticed fact (+ P1 indictment of uniform lag-1 draining)
mcguffin: "shape-aware FIFO recycling"
villain: uniform lag-1 finalize draining combined with non-recycled symmetric pool checkouts
bar: overlap wgrad reduce-scatters across multiple dense GEMMs without HBM blow-up or bitwise drift
pain: 2921.80 ms/step on 256 GB300 GPUs (NT4-Ultra-proxy, lag-1 depth=(1,1)) with RDMA tails stalling backward
suitors: uniform depth >1 across all chains (dies: +35.84 GiB HBM at d=16 on uniform MoE), queue without recycling (dies: drains queue or leaks pool HBM)
dark: keeping lag-1 stalls dense RS behind a single GEMM, while deepening uniformly bloats MoE HBM by +2.81 to +19.2 GB
turn: dense weights rotate through distinct shapes (fc2 -> fc1 -> proj -> qkv) so dense residual drops to +0 MB at d=16, while grouped MoE drives 100% of HBM growth (measured in PR #7083)
tags: ❶ Bound FIFO finalize depth by chain type  ❷ Recycle matching symmetric send buffers via rs_event  ❸ Drain per backward via GraphTask & batch routed adds
release: 2893.85 ms/step (-27.95 ms / +0.97% throughput) at +0.02 GiB device HBM (100% bitwise exact across 10 deterministic iters)
url: https://github.com/NVIDIA/Megatron-LM/pull/7083
-->

# GTP wgrad reduce-scatters stall backward at lag one
%% beat: hook
![GTP backward launches wgrad GEMMs and async reduce-scatters on symm_pool](figures/d1_01_hook_gtp.png){right 55%}
- `GTP_remat` shards dense and MoE weights across 64 GPUs
- Async wgrad reduce-scatters (`RS`) overlap backward GEMMs
- Lag-1 `_INFLIGHT_WGRAD_RS` fence stalls the very next weight

# Lag-1 wgrad finalize caps 256-GPU GB300 training at 2921.8 ms
%% beat: stakes
%% big: 2921.8 ms
%% sub: mean step time at baseline depth (1, 1) on 256 GB300 GPUs (64 nodes, EP64, GTP64, MXFP8)
%% source: NVIDIA/Megatron-LM PR #7083 (NT4-Ultra-proxy, seq_len=8192, MBS=1, GBS=256, iters 10-25)

# Running example: dense shapes rotate while MoE shapes repeat
%% beat: background
![Toy: dense chain rotates fc2-fc1-proj-qkv while MoE chain repeats uniform E,H,D](figures/d1_02_bg_toy.png){full}
<!-- notes: 这是全篇沿用的运行示例。左侧是密集层反向链，依次遍历 L1 的 fc2、fc1、proj 和 qkv 四个权重，它们的张量形状互不相同，因此在对称缓冲池 symm_pool 中对应四个独立槽位，走到下一层 L0 时正好轮流复用。右侧是分组 MoE 链 egtp_fc2 与 egtp_fc1，每一层的专家权重形状完全相同，如果队列同时积压多个深度，就必须在 HBM 中并存多份大缓冲。 -->

# Stock GTP drains the entire chain queue on every RS
%% beat: background
![Lag-1 drain pops RS(fc2) before proj can start](figures/d1_03_bg_lag1.png){right 55%}
- `_INFLIGHT_WGRAD_RS[chain_id]` holds pending RS entries
- Issuing `RS(fc1)` calls `_drain_wgrad_reduce_scatters(queue)`
- Any RS outlasting one GEMM stalls backward compute
<!-- notes: 看图中的时间轴，现有代码采用严格的 lag-1 同步语义：当 L1.fc2 的 wgrad GEMM 结束后启动异步 reduce-scatter，紧接着执行 L1.fc1 的 GEMM。然而一旦 fc1 发出自己的 RS，框架就立即调用 _drain_wgrad_reduce_scatters 清空队列，把所有未完成的通信强制等在原地，导致 RDMA 通信尾延迟直接卡死后续 proj 的计算流。 -->

# Uniform depth across all chains explodes grouped MoE HBM
%% beat: suitor
![Suitor 1: depth 4 on grouped MoE holds 4 identical E,H,D buffers live](figures/d1_04_suitor_uniform.png){right 55%}
- Raising global depth lets RS overlap multiple GEMMs
- Grouped `egtp_fc1` / `egtp_fc2` share identical shapes
- !!HBM jumps +35.84 GiB!! at `d=16` (`+19,200 MB` MoE)
<!-- notes: 第一个朴素方案是对所有计算链统一放大队列深度，例如设到 d=4 或 d=16。左上方密集链虽然受益，但下方分组 MoE 链中连续各层的 egtp_fc2 形状一模一样，没法复用同一块发送缓冲。结果深度设为 d 时就必须同时驻留 d 份大型专家缓冲，在 256 卡实测中 d=16 仅这一项就暴涨了 35.84 GiB 显存，根本不可持续。 -->

# Deeper queueing without recycling either stalls or leaks pool HBM
%% beat: suitor
![Suitor 2: symm_pool full either forces _drain_own_rs or permanent pool allocation](figures/d1_05_suitor_no_recycle.png){right 55%}
- Under `--gtp-remat-nccl-ub`, `L0.fc2` requests `B_fc2`
- `has_free()` returns False while `L1.fc2` sits in FIFO
- !!Either drains queue!! or permanently grows `symm_pool`
<!-- notes: 第二个问题是即便只对密集链放宽深度，到了下一层 L0.fc2 申请对称发送缓冲时仍会撞墙。因为上一层 L1.fc2 虽然通信已在总线上跑完，但对象还留在队列里未出队，symm_pool.has_free() 返回 False。此时如果回退去调用 _drain_own_rs，整条重叠队列直接被刷空；如果硬分配新缓冲，由于对称池永不缩容，就会留下永久性的 HBM 泄漏。 -->

# Villain: uniform lag-one draining ignores chain shape diversity
%% beat: villain
![Villain: single drain policy blinds GTP to dense shape rotation vs uniform MoE](figures/d1_06_villain.png){full}
> Neither NCCL RS nor GEMMs are broken: ==uniform lag-1 draining== ignores shape reuse
<!-- notes: 真正导致性能与显存僵局的结构性根因，是单一的入队与释放策略。框架把异构形状的密集链（fc2 到 qkv 不断轮换）和同构形状的分组 MoE 链（每层尺寸完全相同）一视同仁地锁死在 lag-1 清空规则里，同时对称缓冲池又缺乏针对已排队元素的异步回收机制，无法在不清空队列的前提下拿回已完成通信的缓冲。 -->

# Lag-one stalls compute while uniform queueing explodes MoE HBM
%% beat: dark
![Dark moment: (a) lag-1 stalls dense RS (b) depth 4..16 bloats uniform MoE](figures/d1_07_dark_dilemma.png){full}
<!-- notes: 这使优化陷入两难境地。看左图面板 a，守住 depth=1 可以保证零额外显存，但只要密集层任意一次 RS 超过单个 GEMM 时长，RDMA 尾延迟就暴露在关键路径上。看右图面板 b，统一把深度拉高到 4 至 16，密集层的重叠确实改善了，但同构 MoE 层同时在 HBM 堆积多份未回收大张量，引发严重的内存膨胀。 -->

# Measured fact: MoE drives 100% of HBM growth while dense flattens
%% beat: observation
![Depth sweep on 256 GB300s: MoE grows +19,200 MB at d=16 while dense drops to +0 MB](figures/d1_chart_depth_hbm.png){right 55%}
- Swept `depth = {1, 2, 4, 8, 16}` on 256 GB300 GPUs
- MoE grows linearly: `+2,400 -> +19,200 MB`
- Dense residual shrinks to **+0 MB** (`d=16`, FLAT)
<!-- notes: PR #7083 在 256 张 GB300 GPU 上做的深度扫描实测揭示了关键事实。从柱状图可以清楚看到，当队列深度从 2 升到 16 时，红色的分组 MoE 链显存开销呈线性暴涨，从 2400 MB 一路飙升到 19200 MB；而蓝色的密集链在对称池回收作用下，增量从 480 MB 逐级衰减，在 d=16 时彻底归零（+0 MB），证明全部持久显存代价几乎完全来自 MoE。 -->

# Insight: bound FIFO by chain type and recycle dense buffers
%% beat: insight
![Before: uniform lag-1 vs Ours: dense FIFO d=4 with recycling + MoE d=1](figures/d1_08_insight.png){full}
> ==Shape-aware FIFO recycling== captures ~83% of speedup at `+0.02 GiB` device HBM
<!-- notes: 基于这一实测洞察，PR #7083 将方案拆分为形状感知的双轨策略。左侧是原有的统一 lag-1 机制；右侧是新方案：对拥有四类不同形状的密集链开启深度为 4 的有界 FIFO 队列，并配合基于 rs_event 的异步发送缓冲回收，使显存开销接近零；而对同构的分组 MoE 链保持默认深度 1，彻底绕开显存暴涨陷阱。 -->

# Three challenges to realize shape-aware FIFO wgrad overlap
%% beat: challenges
- ❶ Overlap dense RS across GEMMs without breaking MoE or partial CG → ==Chain-Policy FIFO==
- ❷ Reuse in-flight symmetric buffers without draining the queue → ==Event-Guarded Recycling==
- ❸ Prevent queued RS leaks across microbatches and nested backwards → ==GraphTask Scoped Drain==

# Bounded FIFO, rs_event recycling, and GraphTask drain in GTP
%% beat: overview
![Overview: Buffer Checkout (2) -> Bounded FIFO Queue (1) -> GraphTask Scoped Drain (3)](figures/d1_09_overview.png){full}
<!-- notes: 这是集成到 Megatron-Core GTP 中的完整架构总览。当反向计算申请缓冲时，若 symm_pool 已满，先走挑战二的事件保护回收路径从队列借回旧缓冲；随后将异步 RS 推入挑战一的链级有界队列 _INFLIGHT_WGRAD_RS，按密集 d=4 与 MoE d=1 弹出队头完成叠加；最后由挑战三挂载在 autograd GraphTask 上的回调在每个反向结束时精确排空队列。 -->

# ❶ Lag-one fence forces fc1 to stall before proj starts
%% beat: quest
![Quest 1 problem: lag-1 drain stops backward after 1 GEMM of slack](figures/d1_10_q1_problem.png){full}
<!-- notes: 先看挑战一在密集链上的具体表现。L1.fc2 发出异步 RS 后，紧接着只跑了 L1.fc1 一个 GEMM。在 lag-1 策略下，L1.fc1 发射自己的 RS 时强制等待 fc2 的通信彻底落盘，算力流上出现红色阴影等待气泡；同样的停顿在 proj 与 qkv 之间反复发生，每次通信都只有一层 GEMM 的掩盖窗口。 -->

# ❶ Strawman: unbounded queues or uniform d=2 waste HBM or stall
%% beat: strawman
![Strawman: (a) unbounded queue breaks partial CG and MoE HBM (b) d=2 misses overlap](figures/d1_11_q1_straw.png){full}
<!-- notes: 解决这一问题时有两个常见误区。左图盲目取消队列上限且不区分链类型，会导致分组 MoE 链吃掉超过 35 GiB 显存，并且破坏局部逐层 CUDA Graph 对静态环槽位的 lag-1 契约。右图只敢把密集和 MoE 都设到深度 2，实测显示 dense(2,1) 仍会遭遇瞬时抖动窗口而未提速，而 MoE(1,2) 却已多占 2.81 GiB 显存。 -->

# ❶ Policy-gated FIFO bounds _INFLIGHT_WGRAD_RS per chain type
%% beat: mechanism
![Quest 1 step 1: 4 dense weights queued in _INFLIGHT_WGRAD_RS](figures/d1_12_q1_mech_s1.png){full}
--
![Quest 1 step 2: 5th weight L0.fc2 pushes queue past depth=4](figures/d1_12_q1_mech_s2.png){full}
--
![Quest 1 step 3: pop oldest L1.fc2 and finalize while keeping 4 newest](figures/d1_12_q1_mech_s3.png){full}
<!-- notes: 看动画展示的核心机制。第一步，L1 的 fc2、fc1、proj、qkv 四个权重依次入队，此时队列长度为 4，不触发任何同步等待。第二步，下一层 L0.fc2 发起 RS 入队，长度变为 5 超过 wgrad_finalize_depth=4。第三步，系统只弹出最老的队头 L1.fc2 执行 wait 与 main_grad 累加，其余三项继续在后台与计算重叠；而 MoE 与局部图链由策略函数锁定在深度 1。 -->

# ❷ Full symm_pool blocks L0.fc2 without recycling
%% beat: quest
![Quest 2 problem: symm_pool.has_free() is False while B_fc2 waits in FIFO](figures/d1_13_q2_problem.png){full}
<!-- notes: 进入挑战二：当运行到 L0.fc2 时，它向 symm_pool 请求与 L1.fc2 相同尺寸的发送缓冲。尽管 L1.fc2 的物理通信其实早已发完，但因出队被延迟到深度 4，缓冲槽位 B_fc2 尚未归还，has_free() 返回 False。如果不做特殊处理，就会回退调用 _drain_own_reduce_scatter 甚至被迫新开缓冲。 -->

# ❷ Strawman: draining queue kills depth-4; unordered skip breaks sizing
%% beat: strawman
![Strawman: draining queue kills overlap; skipping larger RS causes ordering hazard](figures/d1_14_q2_straw.png){full}
<!-- notes: 这里也有两种不可取的做法。左侧是把整个队列清空以换取槽位，这虽然安全，却把 L1.fc1、proj 和 qkv 的重叠窗口一并毁掉，让深度 4 形同虚设。右侧则是无条件在队列中跳跃寻找任意小尺寸槽位回收，但如果前方还卡着一个未回收的大尺寸 RS，就会打破缓冲区释放序并导致碎片化与潜在冲突。 -->

# ❷ Event-guarded recycling reuses matching buffers without draining
%% beat: mechanism
![Quest 2 step 1: queue contains L1.fc2, larger L1.fc1, and L1.proj](figures/d1_15_q2_mech_s1.png){full}
--
![Quest 2 step 2: scan queue matching shape, dtype, group, and completion event](figures/d1_15_q2_mech_s2.png){full}
--
![Quest 2 step 3: release _wgrad_input_bufs guarded by param.rs_event](figures/d1_15_q2_mech_s3.png){full}
<!-- notes: 来看 _recycle_inflight_symm_wgrad_buf 的三步精准回收。第一步，L0.fc2 在无活跃句柄时触发扫描。第二步，沿着队列从头检查：要求单权重、同 numel、同 dtype、同通信组且已记录完成事件；一旦遇到尺寸更大的未回收条目（如 L1.fc1）就立即停止扫描，确保大小有序。第三步，只释放旧条目的输入发送缓冲并附带 rs_event 事件锁，下一层 GEMM 仅靠 GPU 事件等待即可无缝复用，完全不清空队列。 -->

# ❸ Queued RS can outlive backward and miss DDP grad-ready
%% beat: quest
![Quest 3 problem: queued RS misses DDP bucket grad-ready at microbatch end](figures/d1_16_q3_problem.png){full}
<!-- notes: 挑战三聚焦边界收尾。当一个微批次的反向传播走到末尾，最后几个权重（如 L0 的 proj 和 qkv）的异步 RS 仍然留在 FIFO 队列里尚未出队累加。如果不在反向结束前精确排空，梯度就不会写入 main_grad，DDP 桶也不会收到 grad-ready 信号，在嵌套或重叠反向传播场景下更会引发跨微批次梯度错乱。 -->

# ❸ GraphTask callback drains per backward; _foreach_add_ batches experts
%% beat: mechanism
![Quest 3 step 1: enqueue attaches callback on active GraphTask](figures/d1_17_q3_mech_s1.png){full}
--
![Quest 3 step 2: GraphTask end drains queue through param; _foreach_add_ fuses routed add](figures/d1_17_q3_mech_s2.png){full}
<!-- notes: 解决方案如动画两步所示。第一步，每当非捕获模式下有异步 RS 入队，_schedule_drain_at_backward_end 就向当前 autograd GraphTask 注册回调，将其绑定到本次反向作用域。第二步，当前反向一结束，回调立即精确排空至该条目为止，确保在 DDP 桶检查前完成写入，并支持嵌套反向隔离；同时对多权重路由专家改用一次 torch._foreach_add_ 批量累加，减少碎核开销。 -->

# Putting it together: zero-stall depth-4 overlap across dense layers
%% beat: together
![Putting it together: L1.fc2->fc1->proj->qkv overlap RS; L0.fc2 recycles B_fc2 via rs_event](figures/d1_18_together.png){full}
<!-- notes: 将三个机制串联在完整时间轴上：L1 的四个异构权重连续发射 wgrad GEMM 与异步 RS，在深度 4 队列中充分重叠 RDMA 传输而零停顿（挑战一）；到达 L0.fc2 时通过 rs_event 无阻塞回收 B_fc2 继续复用（挑战二）；微批次反向结束时 GraphTask 回调安全收尾并触发 DDP 归约（挑战三），实现计算与通信的高效流水化。 -->

# Evaluation setup
%% beat: eval_setup
- **Cluster**: 256 GB300s (64 nodes, `NT4-Ultra-proxy`), `EP64`, `GTP64`, `EGTP4`, MXFP8, eager
- **Run**: `MBS=1`, `GBS=256`, `seq=8192`, iters `10-25` + 10-iter deterministic sweep
- **Questions**:
  - Q1: Speedup & HBM of dense `d=4` vs `(2,2)`? (❶❷)
  - Q2: Does recycling flatten dense HBM to `d=16`? (❷)
  - Q3: Does FIFO stay bitwise exact under determinism? (❶❷❸)

# ❶❷ Dense d=4 cuts 27.95 ms at +0.02 GiB HBM
%% beat: result
![5-arm ablation on 256 GB300s: dense_only (4,1) gets -27.95 ms at +0.02 GiB](figures/d1_chart_ablation.png){right 55%}
- `dense_only (4,1)`: `2893.85 ms` (`-27.95 ms`, **+0.97%**)
- Captures **~83%** of `both (2,2)` gain (`-33.68 ms`)
- Device HBM: **+0.02 GiB** (`+20 MB`) vs `+3.30 GiB`
> Takeaway: Dense `d=4` captures 83% of max speedup at ~0 HBM cost.

# ❶❷❸ Depth 1..16 stays bitwise exact at 0 MB dense residual
%% beat: result
![Depth sweep d=1..16: dense HBM residual falls to +0 MB while all 10 iters stay bitwise exact](figures/d1_chart_determinism.png){right 55%}
- Dense HBM: `+480 -> +200 -> +24 ->` **+0 MB** (`d=16`)
- MoE HBM: `+2,400 -> +4,800 -> +9,600 -> +19,200 MB`
- **100% bitwise identical** (`lm_loss`, `grad_norm`) across 10 iters
> Takeaway: Recycling flattens dense HBM to 0 MB with exact determinism.

# Summary
%% beat: summary
- **Pain → Insight**: Lag-1 RS stalls backward (`2921.80 ms`); dense shapes rotate while MoE repeats
- **❶ Chain-policy FIFO**: Dense `d=4` saves **27.95 ms (+0.97%)** at `+0.02 GiB` HBM
- **❷ Event recycling**: Dense residual drops to **+0 MB** (`d=16`)
- **❸ GraphTask drain**: **100% bitwise exact** (10 iters)
- **Source**: `github.com/NVIDIA/Megatron-LM/pull/7083`
%% qr: https://github.com/NVIDIA/Megatron-LM/pull/7083
