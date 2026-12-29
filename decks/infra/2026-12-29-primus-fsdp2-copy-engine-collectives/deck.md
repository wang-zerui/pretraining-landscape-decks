---
title: "Copy-Engine (SDMA) FSDP2 All-Gather & Reduce-Scatter"
authors: "Pretraining Infra Survey (Source: AMD Primus PR #1753)"
affiliations: "AMD ROCm Primus · AutoModel · FSDP2 · 8x MI355X"
venue: "Industrial Pretraining Infra Landscape (2026)"
url: "github.com/AMD-AGI/Primus/pull/1753"
theme: light
font: FreeSans
accent: "#1F4E79"
problem: "#C00000"
good: "#2E7D32"
page_numbers: true
minutes: 12
---

<!-- story:
plot: P4 old dream, new substrate (+ P2 unnoticed fact: copy engines free compute CUs for FSDP2)
mcguffin: "two-vote symmetric copy-engine collectives"
villain: CU-contending RCCL kernels plus persistent symmetric-memory output FDs and uncoordinated rank attach
bar: move both FSDP2 all_gather and reduce_scatter onto hardware SDMA copy engines with zero hangs or FD exhaustion
pain: 1280.6 ms/step on main (1250.2 ms with SDMA env alone) on 8x MI355X FLUX.1-schnell BF16 pretraining
suitors: SDMA all_gather only (dies: leaves reduce_scatter on RCCL CUs), per-unit symm_mem grad output (dies: exhausts cuMem FDs)
dark: keeping collectives on RCCL wastes CUs, while naive symmetric-memory attach hangs on mismatched ranks or leaks FDs
turn: SDMA launch settings save -26.5 ms, and moving both AG+RS onto copy engines via 1 staging buffer saves -49.4 ms more (-79.8 ms vs main, measured in PR #1753)
tags: ❶ Two-vote gated lazy attach on nccl2  ❷ Zero-CTA SymmMemAllGather  ❸ Single-staging-buffer CopyEngineReduceScatter
release: 1200.8 ms/step (-49.4 ms / -4.0% from collectives alone; -79.8 ms / -6.2% vs main) at +0.8 GB HBM
url: https://github.com/AMD-AGI/Primus/pull/1753
-->

# FSDP2 collectives compete with GEMMs for GPU compute units
%% beat: hook
![FSDP2 overlaps AllGather and ReduceScatter with GEMMs, but RCCL CTAs steal CUs](figures/d2_01_hook_fsdp2.png){right 55%}
- FSDP2 overlaps `all_gather` and `reduce_scatter` with blocks
- Default RCCL runs ring collectives as shader CTAs on CUs
- Hardware copy engines (`SDMA`) sit idle during training

# RCCL compute kernels leave FLUX.1-schnell at 1280.6 ms/step
%% beat: stakes
%% big: 1280.6 ms
%% sub: mean step time on main (8x MI355X, FLUX.1-schnell BF16, 100 steps)
%% source: AMD-AGI/Primus PR #1753 (rocm/primus:v26.11, torch 2.15.0, RCCL 2.32.7)

# Running example: 57 FSDP2 units on 8x MI355X with CUs and SDMA
%% beat: background
![Toy: root FSDPState manages U1..U57 across Rank 0..7 with CUs and SDMA](figures/d2_02_bg_toy.png){full}
<!-- notes: 这是全篇沿用的运行示例。左侧是 AutoModel FSDP2 的模型层级：root FSDPState 保持默认通信，旗下 57 个非根单元 U1 到 U57（含 FLUX.1-schnell 的双流与单流块）在 8 张 MI355X 上运行。右侧展示单卡引擎分工：Compute Units 负责 BF16 GEMM 计算，而硬件 Copy Engines（SDMA）只有在对称内存注册且开启 NCCL_CTA_POLICY=2 时才接管零 CTA 拷贝。 -->

# Stock RCCL executes both collectives on compute-unit shaders
%% beat: background
![Stock RCCL ring kernels share GPU CUs with GEMMs and round BF16 per hop](figures/d2_03_bg_rccl_cta.png){right 55%}
- Every unit `U1..U57` triggers `all_gather` and `reduce_scatter`
- RCCL launches shader CTAs that contend with GEMMs
- Legacy `ProcessGroupNCCL` never publishes to `symm_mem`
<!-- notes: 默认运行环境下，所有 57 个单元的 all_gather 与 reduce_scatter 全部走标准 RCCL 内核。如右图所示，这些通信算子本身也要占用计算单元启动 shader CTA，与流上的矩阵乘展开竞争；同时 BF16 环形 reduce_scatter 每经过一个 rank 都要舍入一次，而 torch 2.15 默认关闭 nccl2 引擎，根本无法向对称内存暴露通信器。 -->

# Moving only all-gather leaves reduce-scatter on GPU CUs
%% beat: suitor
![Suitor 1: SymmMemAllGather moves AG to SDMA but leaves RS on RCCL CUs](figures/d2_04_suitor_ag_only.png){right 55%}
- Existing TorchTitan SDMA recipe replaces `all_gather` only
- Backward `reduce_scatter` still runs on RCCL shader CTAs
- !!Half of FSDP2 collective traffic!! stays on compute CUs
<!-- notes: 第一个已有做法是像 Primus 的 TorchTitan 指南那样，只用 SymmMemAllGather 替换参数收集。这样前向与反向的 all_gather 确实迁到了零 CTA 的 SDMA 拷贝引擎，但梯度规约 reduce_scatter 依然留在 RCCL 计算内核里，在反向阶段继续与梯度计算抢占 CU 资源，错失了一半的硬件卸载红利。 -->

# Allocating persistent grads in symm_mem exhausts cuMem FDs
%% beat: suitor
![Suitor 2: allocating 57 unit .grad outputs in symm_mem hits FD limit](figures/d2_05_suitor_per_unit_symm.png){right 55%}
- FSDP2 retains `reduce_scatter` outputs as persistent `.grad`
- Putting `.grad` in `symm_mem` pins per-unit cuMem segments
- !!57+ units exhaust file descriptors!! before training finishes
<!-- notes: 第二个误区是试图让每个 FSDP2 单元的 reduce_scatter 输出直接分配在对称内存池里。由于 FSDP2 会把输出张量作为持久化的梯度一直保留到优化器更新，57 个单元会不断申请并钉住大量对称内存段，每个注册段都会消耗进程文件描述符，很快就会触及系统 FD 上限或撑爆注册池。 -->

# Villain: CU-contending kernels, output-owner trap, and rank skew
%% beat: villain
![Villain: compute-CTA RCCL, persistent .grad FD leak, and uncoordinated attach](figures/d2_06_villain.png){full}
> Neither FSDP2 nor SDMA hardware is broken: ==compute-CTA kernels & naive symm_mem== block offload
<!-- notes: 阻碍全量 SDMA 卸载的结构性根因有三重。第一是 RCCL 默认跑在 CU 上，且旧版 ProcessGroupNCCL 不导出对称通信器；第二是 FSDP2 持久持有 reduce_scatter 输出，导致无法直接复用对称内存池；第三是跨 rank 或多硬件队列稍有不一致就会在首次前向死锁或让计算流卡在拷贝等待后。 -->

# Keeping RCCL stalls GEMMs while naive attach hangs or leaks
%% beat: dark
![Dark moment: (a) RCCL shares CUs (b) naive symm_mem hangs or leaks FDs](figures/d2_07_dark_dilemma.png){full}
<!-- notes: 这形成了严峻的两难困境。左图显示如果继续留在默认 RCCL，计算和通信在 CU 上长期互相抢占，SDMA 引擎只能闲置；右图显示如果直接强行启用对称内存，一旦某张卡环境不达标、或使用 2 个硬件队列、或把所有梯度放进对称池，就会立刻遇到死锁挂起、FD 耗尽或计算流被阻塞的问题。 -->

# Measured fact: SDMA collectives cut 49.4 ms beyond launch env
%% beat: observation
![8x MI355X FLUX.1-schnell: launch env saves -26.5 ms; AG+RS on CE saves -49.4 ms more](figures/d2_chart_waterfall.png){right 55%}
- `main`: `1280.6 ms` | `CE off`: `1276.8 ms` (noise)
- Launch env alone (`nccl2 + rccl_sdma + 4 queues`): `1250.2 ms` (`-26.5 ms`)
- **Adding CE AG + RS**: **1200.8 ms** (`-49.4 ms` / **-4.0%**)
<!-- notes: 在 8 张 MI355X 上的逐项实测把收益拆解得一清二楚。关闭开关时与主干分支几乎无异（1276.8 对 1280.6 ms）；仅开启 nccl2、rccl_sdma 和 4 硬件队列环境可降 26.5 ms；而在此基础上真正打开 copy-engine all_gather 与 reduce_scatter 后，单步耗时再降 49.4 ms 来到 1200.8 ms，累计比主干快了 79.8 ms。 -->

# Insight: zero-CTA all-gather plus one shared symm_mem staging RS
%% beat: insight
![Before: RCCL kernels on CUs vs Ours: SymmMemAllGather + 1 staging buffer RS on SDMA](figures/d2_08_insight.png){full}
> ==Two-vote symmetric copy-engine collectives== offload AG & RS with 1 shared staging buffer
<!-- notes: PR #1753 的核心洞察把两类通信解耦并统一到硬件拷贝引擎。前向与反向的 all_gather 采用 PyTorch 的 SymmMemAllGather 走零 CTA 拷贝；而 reduce_scatter 保持输出梯度在普通显存，只为每个进程组分配一块共享的对称内存暂存区，用 SDMA 执行 all_to_all_single 后在本地 FP32 求和，并由双轮投票守住集群安全。 -->

# Three challenges to realize copy-engine FSDP2 collectives
%% beat: challenges
- ❶ Guarantee all-or-none cluster attach and clean exit → ==Two-Vote Lazy Attach==
- ❷ Move parameter `all_gather` off GPU CUs bit-identically → ==Zero-CTA SymmMemAllGather==
- ❸ Run `reduce_scatter` via SDMA without leaking per-unit FDs → ==Single-Staging-Buffer RS==

# Two-vote attach, SymmMemAllGather, and single-staging RS
%% beat: overview
![Overview: Two-Vote Lazy Attach (1) -> SymmMemAllGather (2) + CopyEngineReduceScatter (3)](figures/d2_09_overview.png){full}
<!-- notes: 这是 Primus AutoModel 后端中的整体架构。左下角展示环境前提（Linux 6.8+、torch 2.15+、nccl2 与至少 4 个硬件队列）。挑战一的 ce_common 在根模块 _lazy_init 时执行两轮全卡投票与 rendezvous 探针；通过后，挑战二的 SymmMemAllGather 接管全部非根单元参数收集，挑战三的 CopyEngineReduceScatter 则通过单暂存区接管梯度规约。 -->

# ❶ Unready ranks or 2 HW queues hang or stall compute
%% beat: quest
![Quest 1 problem: rank mismatch hangs symm_mem.rendezvous across ranks](figures/d2_10_q1_problem.png){full}
<!-- notes: 先看挑战一在集群部署中的痛点。如果 8 张卡里只要有 1 张卡内核太旧、缺少 NCCL_CTA_POLICY=2、或者误用了 legacy ProcessGroupNCCL，其余 7 张卡进入 symm_mem.rendezvous 时就会无限挂起。此外，流水线并行不同 stage 到达首次前向的时间不一致，同样无法在初始化点对齐。 -->

# ❶ Strawman: local skip deadlocks; 2 HW queues serialize streams
%% beat: strawman
![Strawman: (a) skipping lazy_init locally hangs peers (b) 2 HW queues stall GEMMs](figures/d2_11_q1_straw.png){full}
<!-- notes: 有两个常见错误。左图如果某张卡检测到条件不满足就干脆不打 _lazy_init 补丁，其他卡就会在集体通信里死等它投票。右图是沿用启动器默认的 GPU_MAX_HW_QUEUES=2：此时拷贝引擎流和计算流被迫复用同一个硬件队列，计算核会被拷贝流上的远端等待事件卡住，反而把性能拖慢。 -->

# ❶ Two-vote _lazy_init ensures all-or-none attach and safe exit
%% beat: mechanism
![Quest 1 step 1: check Linux/torch/env and run Vote 1 in _lazy_init](figures/d2_12_q1_mech_s1.png){full}
--
![Quest 1 step 2: build comms, test rendezvous_error, and run Vote 2](figures/d2_12_q1_mech_s2.png){full}
--
![Quest 1 step 3: atomically attach U1..U57 or fall back to RCCL + pin pools](figures/d2_12_q1_mech_s3.png){full}
<!-- notes: 看动画展示的三步安全挂载流程。第一步，所有卡即使本地检查失败也必须挂载钩子，在首次前向发起第一轮 all_reduce(MIN) 投票（同时拒绝 DDP、Megatron-FSDP 和 PP>1）。第二步，各卡构建通信器并探针测试 symm_mem.rendezvous，捕获 legacy NCCL 报错后再投第二票。第三步，两票全过才统一替换 U1..U57，并在退出时用 Py_IncRef 钉住对称池防止析构崩溃。 -->

# ❷ Standard FSDP2 all-gather steals CUs from overlapped blocks
%% beat: quest
![Quest 2 problem: U2 all_gather launches RCCL CTAs alongside U1 GEMMs](figures/d2_13_q2_problem.png){full}
<!-- notes: 进入挑战二：在 FLUX.1-schnell 的层间重叠执行中，当 U1 正在做矩阵乘时，U2 需要通过 all_gather 聚合分片权重。默认路径下参数输出分配在普通 CUDA 显存，RCCL 只能启动占用计算单元的 kernel 来搬运，白白消耗算力资源，而硬件 SDMA 拷贝引擎却完全没用上。 -->

# ❷ SymmMemAllGather offloads U1..U57 to zero-CTA SDMA copies
%% beat: mechanism
![Quest 2 step 1: attach set_custom_all_gather on non-root units U1..U57](figures/d2_14_q2_mech_s1.png){full}
--
![Quest 2 step 2: SymmMemAllGather outputs to symm_mem pool for zero-CTA SDMA](figures/d2_14_q2_mech_s2.png){full}
<!-- notes: 看动画两步解决方式。第一步，ce_all_gather 对所有非根单元（或 fsdp_ce_all_gather_modules 指定前缀）按进程组调用 set_custom_all_gather。第二步，挂载 PyTorch 原生 SymmMemAllGather("NCCL")，让输出张量直接落入对称内存池；由于已开启 NCCL_CTA_POLICY=2，RCCL 自动切入零 CTA 的 hipMemcpyBatchAsync 拷贝引擎路径，且字节级完全一致。 -->

# ❸ Persistent .grad outputs cannot live inside symm_mem
%% beat: quest
![Quest 3 problem: FSDP2 keeps RS output as .grad so symm_mem pins 57 FDs](figures/d2_15_q3_problem.png){full}
<!-- notes: 挑战三最为精妙：为什么不能照搬 all_gather 的方式处理 reduce_scatter？因为 FSDP2 把 reduce_scatter 的输出张量直接作为模型参数的 .grad 持久保存到 step() 结束。如果让 57 个单元的输出全部从对称内存池分配，就会导致大量持久化段不断占据注册表与文件描述符，彻底失去共享池的意义。 -->

# ❸ Strawman: unsynchronized staging races; async/other ops break contract
%% beat: strawman
![Strawman: (a) overwriting staging without event races (b) async RS breaks staging](figures/d2_16_q3_straw.png){full}
<!-- notes: 即使改用一块共享暂存区，也存在两个陷阱。左图如果不在每次调用前后同步流事件，下一层的 all_to_all 就会覆盖上一层仍在读取求和的暂存区，或在暂存区扩容释放时引发跨流踩踏。右图如果硬接 async_op=True 或 AVG/SUM/PREMUL_SUM 之外的规约操作，暂存区生命周期会破坏异步 Work 句柄语义，必须干净回退 RCCL。 -->

# ❸ One symm_mem staging buffer + all_to_all_single + FP32 sum
%% beat: mechanism
![Quest 3 step 1: wait _staging_free and grow uint8 symm_mem buffer](figures/d2_17_q3_mech_s1.png){full}
--
![Quest 3 step 2: run SDMA all_to_all_single into staging buffer](figures/d2_17_q3_mech_s2.png){full}
--
![Quest 3 step 3: reduce locally in FP32 to ordinary output_tensor and record event](figures/d2_17_q3_mech_s3.png){full}
<!-- notes: 看 CopyEngineReduceScatter 的三步设计。第一步，每个进程组仅维护一个按字节按需扩容的 uint8 对称暂存区 _staging，每次使用前先等待 _staging_free 事件并调用 record_stream。第二步，调用 dist.all_to_all_single 让各卡分片经 SDMA 搬入暂存区。第三步，在本地用 FP32 累加求均值、求和或预乘和写入普通显存 output_tensor 并记录事件，只做一次最终精度舍入。 -->

# Putting it together: CUs compute GEMMs while SDMA handles AG & RS
%% beat: together
![Putting it together: CUs run U1/U2 GEMMs while SDMA runs AG and all_to_all RS on 4+ queues](figures/d2_18_together.png){full}
<!-- notes: 完整流水线协同运转时，得益于两轮投票安全挂载与至少 4 个硬件队列（挑战一），计算单元专心执行 U1 和 U2 的前反向 GEMM，不再被 RCCL CTA 干扰；硬件 SDMA 引擎并行承担参数 all_gather（挑战二）与单暂存区 all_to_all 通信（挑战三），只在最后由本地极快地完成 FP32 归约并写入普通梯度显存。 -->

# Evaluation setup
%% beat: eval_setup
- **Cluster**: 8×MI355X (`rocm/primus:v26.11`, torch 2.15.0, RCCL 2.32.7, Linux 6.8)
- **Workload**: `flux_1_schnell_sq256-BF16`, 100 steps, median over steps `4-98` (2-5 runs)
- **Questions**:
  - Q1: Step time & HBM of CE `AG+RS` vs env & `main`? (❶❷❸)
  - Q2: Are 5-run timings consistent and zero-cost off? (❶)
  - Q3: Does FP32 staging preserve training parity? (❸)

# ❶❷❸ CE AG+RS cuts 49.4 ms (-4.0%) for +0.8 GB HBM
%% beat: result
![8x MI355X 5-run step times and peak memory: 1200.8 ms (-49.4 ms / -6.2% vs main), +0.8 GB](figures/d2_chart_steptime.png){right 55%}
- `CE AG+RS`: `1200.8 ms` (`1199.5-1202.0 ms`, SE `0.7 ms`)
- Saves **-49.4 ms (-4.0%)** vs `CE off`, **-6.2%** vs `main`
- Staging buffer costs **+0.8 GB** (`235.3 -> 236.1 GB`)
> Takeaway: Full SDMA offload saves -4.0% reliably for +0.8 GB HBM.

# ❶❷❸ FP32 staging reduction matches loss within 2.3e-5
%% beat: result
![Numerical parity: 4-GPU 1-D BF16 diff 9.5e-3, PREMUL 7.6e-3, 100-step loss within 2.3e-5](figures/d2_chart_parity.png){right 55%}
- **82 CPU unit tests** pass; 4-GPU `2x2` mesh is exact
- 1-D BF16 max diff `9.5e-3` (`7.6e-3` `PREMUL_SUM`, single FP32 round)
- 100-step FLUX.1: loss within **0.000023**, grad norm within **0.001**
> Takeaway: Single-rounding FP32 staging preserves full training parity.

# Summary
%% beat: summary
- **Pain → Insight**: RCCL CTAs contend on CUs (`1280.6 ms`); SDMA AG + 1-buffer RS frees CUs
- **❶ Two-vote attach**: Safe `nccl2` + `4+` HW queues gating; off = unchanged
- **❷ SymmMemAllGather**: Zero-CTA bit-identical all-gather
- **❸ Staging RS**: **-49.4 ms (-4.0%)**, **-6.2% vs main**, `+0.8 GB`, loss `<=2.3e-5`
- **Source**: `github.com/AMD-AGI/Primus/pull/1753`
%% qr: https://github.com/AMD-AGI/Primus/pull/1753
