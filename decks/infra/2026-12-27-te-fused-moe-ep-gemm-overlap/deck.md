---
title: "FusedMoE: Disjoint-SM EP Dispatch/Combine & GEMM Overlap"
authors: "Pretraining Infra Survey (Source: NVIDIA TransformerEngine PR #3906)"
affiliations: "NVIDIA TransformerEngine · CuTeDSL · NCCL EP 0.3.1 · SM10x"
venue: "Industrial Pretraining Infra Landscape (2026)"
url: "github.com/NVIDIA/TransformerEngine/pull/3906"
theme: light
font: FreeSans
accent: "#1F4E79"
problem: "#C00000"
good: "#2E7D32"
page_numbers: true
minutes: 10
---

<!-- story:
plot: P3 hidden slack window (+ P4 old dream, new substrate: Blackwell/Rubin SM10x + NCCL EP >= 0.3.1 readiness signals)
mcguffin: "disjoint-SM tile-and-chunk EP overlap"
villain: coarse-grained layer barriers (Dispatch -> FC1 -> SwiGLU -> FC2 -> Combine) serializing NVLink transfers and grouped GEMMs
bar: overlap EP dispatch/combine with FC1/FC2 grouped GEMMs across both forward and backward in BF16 and MXFP8, supporting CUDA graphs and eager sizing
pain: full dispatch and combine round-trips exposed twice per pass (speedup not measured yet in PR #3906; target bench_moe_overlap.py: 4096 tok/rank, H=7168, FFN=2048, top-k=8, 64 local experts)
suitors: sequential unfused TE ops (dies: full global barrier after Dispatch and FC2 in fwd & bwd), batch-level 1F1B overlap (dies: needs multi-microbatch pipeline, zero intra-op overlap at batch=1)
dark: launching GEMMs early risks reading half-written variable expert slabs or starving comm SMs, while waiting leaves SMs idle
turn: NCCL EP >= 0.3.1 exposes per-256-row dispatch flags and <=1024-col combine push flags on SM 10.0/10.3/10.7 so disjoint SMs run GEMM beside active transfers (verified in ep_gemm.h; speedup not measured yet)
tags: ❶ Signal 256-row dispatch tiles & reclaim SMs  ❷ Push <=1024-col combine chunks & invert bwd  ❸ Enforce BF16/MXFP8 & graph/eager guards
release: not measured yet (PR #3906 delivers C API ep_gemm.h, FusedMoE op, and bench_moe_overlap.py for BF16/MXFP8 eager & graph timing)
url: https://github.com/NVIDIA/TransformerEngine/pull/3906
-->

# MoE layers alternate all-to-all transfers with grouped GEMMs
%% beat: hook
![5-op MoE layer pipeline: MoeDispatch -> FC1 -> ScaledSwiGLU -> FC2 -> MoeCombine](figures/d2_01_hook.png){right 55%}
- Five basic ops per MoE layer forward & backward
- `MoeDispatch` and `MoeCombine` cross NVLink EP ranks
- `FC1`, `SwiGLU`, and `FC2` saturate tensor-core SMs

# Coarse MoE barriers expose EP latency twice per pass
%% beat: stakes
%% big: Not Measured Yet
%% sub: speedup not benchmarked in PR #3906 (target bench_moe_overlap.py: 4096 tok/rank, H=7168, FFN=2048, top-k=8, 64 experts)
%% source: NVIDIA/TransformerEngine PR #3906 (ep_gemm.h, moe_overlap.py, bench_moe_overlap.py)

# Running example: two EP ranks, 256-row slabs, 1024-col chunks
%% beat: background
![Running example: Rank 0/1 with comm_sms=32, 256-row expert slabs E0/E1, and <=1024-col combine chunks C0..C6](figures/d2_02_bg_toy.png){full}
<!-- notes: 全篇围绕这组配置展开演示。左侧是单 NVLink 域内的 Rank 0 与 Rank 1，各保留 32 个通信 SM，其余 SM 执行分组 GEMM，面向 Blackwell SM 10.0/10.3 与 Rubin SM 10.7。中间是接收缓冲区按 256 行对齐切片的专家数据块 E0 与 E1。右侧是 FC2 输出按不超过 1024 列切分的通信块 C0 到 C6，覆盖 H=7168 隐藏维与 FFN=2048。 -->

# Sequential unfused TE ops stall between comm and compute
%% beat: suitor
![Suitor 1: Sequential MoeDispatch -> FC1+GLU+FC2 -> MoeCombine leaves idle gaps](figures/d2_03_suitor_unfused.png){right 55%}
- Dispatch completes before `FC1` launches
- `FC2` completes before Combine pushes
- !!Comm and compute SMs alternate idle!!
<!-- notes: 第一个基线方案是依次串联五个独立的 TransformerEngine 基础算子。图中斜线灰块标出了大量空闲周期：通信 SM 做完分发后，整个 FC1、SwiGLU 和 FC2 期间通信引擎闲置；而分发和聚合期间，计算张量核又在等待全量屏障完成，前向与反向每步都要承受两次完整的通信暴露窗口。 -->

# Batch-level 1F1B overlap misses single-microbatch MoE latency
%% beat: suitor
![Suitor 2: Batch-level 1F1B needs multiple microbatches and fails intra-layer at batch=1](figures/d2_04_suitor_1f1b.png){right 55%}
- Overlaps microbatch 0 comm with microbatch 1 compute
- Requires pipeline schedule and extra memory
- !!Zero intra-op overlap!! when running 1 microbatch
<!-- notes: 第二个方案是依赖 Megatron 层的 1F1B 批级流水线重叠，把微批次 0 的通信和微批次 1 的计算错开执行。但这强依赖多微批次调度与额外激活显存；一旦遇到单微批次训练、序列并行受限或者需要层内即时重叠的场景，单个 MoE 层内部依然是完全串行的。 -->

# Coarse op boundaries force whole-tensor synchronization
%% beat: villain
![Villain: Full global barriers between Dispatch and FC1, and between FC2 and Combine](figures/d2_05_villain.png){full}
> Neither NVLink bandwidth nor GEMM throughput is missing: ==coarse op barriers== block overlap
<!-- notes: 根因既不是 NVLink 带宽不够，也不是分组 GEMM 本身算力不足，而是算子边界上的全张量同步屏障。如图所示，Dispatch 必须把所有专家的 R 行全部写完才放行 FC1；同样地，FC2 必须把全部 H=7168 列算完才交给 Combine 聚合。这人为割裂了天然可流水的块级生产者-消费者关系。 -->

# Overlap early without sync, or wait behind full barriers?
%% beat: dark
![Dilemma: (a) launch GEMM early -> half-written slabs vs (b) keep coarse barriers -> zero overlap](figures/d2_06_dark.png){full}
<!-- notes: 这形成了典型两难。面板 a 如果盲目提前启动 FC1 或 Combine，由于每个专家收到的行数是动态变化的，GEMM 极易读到半写状态或与通信抢占 SM 导致死锁。面板 b 如果保守保留全张量屏障，虽然数据安全且能跑满 SM，却完全丧失层内重叠机会。 -->

# Substrate shift: NCCL EP 0.3.1 signals meet CuTeDSL on SM10x
%% beat: observation
![NCCL EP >= 0.3.1 readiness flags (256-row slabs & <=1024-col chunks) + SM10x CuTeDSL](figures/d2_07_obs_signals.png){full}
<!-- notes: 破局来自软硬件协同的新底座。左侧 NCCL EP 0.3.1 及以上版本提供了细粒度信号原语：分发端每写满 256 行对齐切片就触发一个就绪标志，聚合端则按不超过 1024 列的块发出推送标志。右侧在 Blackwell SM 10.0/10.3 与 Rubin SM 10.7 上，CuTeDSL 外部内核树可按 EpSmConfig 划分互斥 SM 预算来安全消费这些标志。 -->

# Insight: disjoint-SM tile-and-chunk overlap inside `FusedMoE`
%% beat: insight
![Existing full-barrier ops vs Ours FusedMoE disjoint-SM tile and chunk overlap](figures/d2_08_insight.png){full}
> ==Disjoint-SM tile-and-chunk EP overlap== hides dispatch inside FC1 and combine inside FC2
<!-- notes: 核心洞察由此诞生：把 Dispatch、FC1、SwiGLU、FC2 和 Combine 融合成单一 FusedMoE 算子。左图旧方案层层死等；右图新方案通过互斥 SM 划分，让分发写完 256 行即触发 FC1 头部计算，让 FC2 算完首块即启动 Combine 推送，并在反向传播中对称互换，无需修改外层调度即可实现层内重叠。 -->

# Three engineering challenges to fuse MoE forward and backward
%% beat: challenges
- ❶ Overlap variable-row dispatch with FC1 and reclaim SMs → ==256-Row Tile & Tail==
- ❷ Pipeline FC2 chunks and invert backward schedules → ==Chunk Push & Bwd Pairs==
- ❸ Support BF16/MXFP8, CUDA graphs, and safe fallbacks → ==_Operands & Strict Guards==

# `FusedMoE` unifies five ops into four `ep_gemm.h` C calls
%% beat: overview
![Overview: ep_dispatch_gemm_fwd, ep_combine_gemm_fwd, ep_combine_gemm_bwd, ep_dispatch_gemm_bwd](figures/d2_09_overview.png){full}
<!-- notes: 这是 FusedMoE 的四阶段 C API 总览。前向左侧包含两条调用：徽章 1 的 nvte_ep_dispatch_gemm_fwd 重叠分发与 FC1+SwiGLU；徽章 2 的 nvte_ep_combine_gemm_fwd 重叠 FC2 与聚合。反向右侧对称反转：徽章 2 的 combine_gemm_bwd 重叠反向分发与 dGLU+FC2 权重梯度，徽章 3 的 dispatch_gemm_bwd 覆盖反向聚合与精度/图模式守卫。 -->

# ❶ Variable expert slabs and eager host waits stall dispatch
%% beat: quest
![Quest 1 problem: dynamic per-expert slabs and eager DtoH recv_total wait before quantization](figures/d2_10_q1_problem.png){full}
<!-- notes: 来看挑战一的两个分发难点。第一，Rank 0 和 Rank 1 上每个专家收到的行数动态变化，如果只把剩余 SM 静态分给 FC1，一旦分发提前结束，通信 SM 就会在 FC1 尾段闲置。第二，在动态尺寸 eager 模式下，获取总接收行数需要一次设备到主机同步，若不做交叠就会卡住输入量化。 -->

# ❶ Signal 256-row tiles; FC1 head + tail reclaim freed SMs
%% beat: mechanism
![Dispatch+FC1 step 1: eager ep_prepare overlap and dispatch delivering 256-row tiles](figures/d2_11_q1_mech_s1.png){full}
--
![Dispatch+FC1 step 2: FC1+SwiGLU head consumes ready 256-row slabs on other SMs](figures/d2_11_q1_mech_s2.png){full}
--
![Dispatch+FC1 step 3: FC1 tail reclaims freed dispatch comm_sms](figures/d2_11_q1_mech_s3.png){full}
> Eager mode records `counts_ready` after `ep_prepare` so quantization overlaps host wait
<!-- notes: 逐步看徽章 1 的调度。第一步，eager 模式先跑 ep_prepare 并记录 counts_ready 事件，让输入量化与等待行数并行；同时通信 SM 开始按 256 行对齐切片分发并置位信号。第二步，计算 SM 上的 FC1 头部与 SwiGLU 立刻消费就绪切片。第三步，分发一结束，原本占用的 32 个通信 SM 立即接管 FC1 尾部，除非用户设置了 reserved_sms。 -->

# ❷ Combine and backward invert producer-consumer dependencies
%% beat: quest
![Quest 2 problem: combine needs full rows while backward swaps dispatch/combine pairs and adds requant](figures/d2_12_q2_problem.png){full}
<!-- notes: 来看挑战二的两个难点。前向聚合端需要按行对 top-k 结果求和，但 FC2 GEMM 必须先产生整套行，无法在未完成某行全部列时推送完整结果。反向传播更是复杂：梯度流向倒置，FC2 反向必须与反向分发配对，FC1 反向必须与反向聚合配对，且 MXFP8 权重梯度还要插入全 SM 的重量化步骤。 -->

# ❷ Push `<=1024`-col chunks; swap backward overlap pairs
%% beat: mechanism
![Combine+Bwd step 1: FC2 chunk 0 on all SMs then combine pushes <=1024-col chunks](figures/d2_13_q2_mech_s1.png){full}
--
![Combine+Bwd step 2: combine_gemm_bwd overlaps bwd dispatch with dGLU, then all-SM requant and FC2 wgrad](figures/d2_13_q2_mech_s2.png){full}
--
![Combine+Bwd step 3: dispatch_gemm_bwd overlaps bwd combine with FC1 wgrad (or chunked dgrad)](figures/d2_13_q2_mech_s3.png){full}
> Reuses one 128-byte-aligned workspace across all 4 calls (`nvte_ep_overlap_workspace_size`)
<!-- notes: 分步看徽章 2。第一步 combine_gemm_fwd：FC2 先用全卡 SM 算出首块 C0（至多 1024 列），随后释放通信 SM 推送就绪列块，与后续 C1..C6 并行。第二步 combine_gemm_bwd：反向分发与 dGLU 头尾重叠，随后 MXFP8 重量化与 FC2 wgrad 跑满全卡 SM。第三步 dispatch_gemm_bwd：FC1 dgrad 后，反向聚合直接与 FC1 wgrad 重叠，若冻结权重则分块推送 dgrad。 -->

# ❸ MXFP8 scaling, GLU layouts, and graph capture break naive fusion
%% beat: quest
![Quest 3 problem: BF16 vs MXFP8 routing weights, 32-col vs 128-col GLU, eager graph blocks](figures/d2_14_q3_problem.png){full}
<!-- notes: 挑战三聚焦工程与数值约束。BF16 把路由权重乘在 SwiGLU 后，而 MXFP8 必须推迟到 FC2 之后乘，否则会破坏缩放；GLU 支持 32 列交错或整半先 gate 后 up 两种布局，后者要求 FFN 为 128 倍数。此外，eager 模式包含主机同步，不能直接捕获 CUDA 图，且不满足静态要求时不应静默退化或报错混乱。 -->

# ❸ Recipe `_Operands` and strict graph/fallback guards unify execution
%% beat: mechanism
![Guards step 1: _Bf16Operands vs _MXFP8Operands and frozen weight slot pruning](figures/d2_15_q3_mech_s1.png){full}
--
![Guards step 2: capacity CUDA-graph mode vs eager check and NVTE_MOE_OVERLAP fallback](figures/d2_15_q3_mech_s2.png){full}
> Frozen FC1/FC2 skips saving wgrad inputs; static mismatch warns once under `NVTE_MOE_OVERLAP=1`
<!-- notes: 第一步展示两套操作数适配器：_Bf16Operands 与 _MXFP8Operands 共享同一套前反向模板，自动切换路由权重位置、H%512/FFN%256 对齐与激活缓存，并在权重冻结时剔除冗余保存槽位。第二步展示运行守卫：固定 recv_capacity_per_rank (% 256) 允许完整捕获 CUDA 图；静态不兼容时仅警告一次并回退未融合路径，而延迟 wgrad 等动态限制则明确报错。 -->

# Evaluation status: architecture landed; speedup not measured yet
%% beat: setup
![End-to-end 4-call schedule across SM10x; speedup not measured yet in PR #3906](figures/d2_16_together.png){full}
> **Not measured yet**: PR #3906 provides `bench_moe_overlap.py` (`4096` tok/rank, `H=7168`, `FFN=2048`, `top-k=8`, `64` experts), but reports no speedup numbers yet
<!-- notes: 最后把前向与反向四次调用串成完整时间线。当前 PR #3906 已完整合并 C/CuTeDSL/PyTorch 接口并附带 bench_moe_overlap.py 基准脚本，但尚未公布实测耗时与加速比，仅明确支持范围：SM 10.0/10.3/10.7 单 NVLink 域、NCCL EP >= 0.3.1、zero_copy=False 及 alignment=256。 -->

# Summary
%% beat: summary
- Unfused MoE ops expose EP round-trips twice per pass (**not measured yet**)
- ==Disjoint-SM EP overlap== (`FusedMoE`): ❶ `256`-row tiles + tail reclaim, ❷ `<=1024`-col combine + reversed bwd, ❸ BF16/MXFP8 & graph guards
- `github.com/NVIDIA/TransformerEngine/pull/3906` · Thanks! Questions?
%% qr: https://github.com/NVIDIA/TransformerEngine/pull/3906
