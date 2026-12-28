---
title: "When Power Is the Limit: Power-Aware Planning for LLM Training and Serving on AMD Instinct GPUs"
authors: "Anshu Raina, Rajesh Poornachandran, Yanyuan Qin, Kailash Gogineni, Ravi Gupta, Shiksha Patel, et al."
affiliations: "AMD"
venue: "arXiv preprint, v1 · arXiv:2612.35957v1"
url: "arxiv.org/abs/2612.35957"
theme: light
font: FreeSans
accent: "#1F4E79"
problem: "#C00000"
good: "#2E7D32"
page_numbers: true
minutes: 15
---

<!-- story:
plot: P4 forgotten factor / P1 hardware shift (power replaces GPUs as the binding LLM cluster constraint)
mcguffin: "power-aware closed-loop planning"
villain: superlinear s^gamma voltage-clock knees, front-to-rear thermal asymmetry, and phase-dependent power mixes break static TBP/MFU spreadsheets and equal power caps
bar: stay inside facility power budget B and serving TPOT SLA while maximizing lockstep training or disaggregated P/D serving throughput with rootless telemetry
pain: uniform 55% cap on 8xMI325X Qwen3-8B hits 22.2 ms TPOT (misses 20 ms SLA); uniform caps miss SLA in 4/6 cases; default-limit fits miss lowered caps by 22% mean (MI325X) / 11% mean (MI355X, max 52%); datasheet spec models are worse than out-of-the-box in 59% of 64-GPU budget cases
suitors: static uniform power caps (dies: rear warm GPUs throttle first and stall lockstep training / decode misses TPOT in 4/6 cases), fewer GPUs at full TBP (dies: runs above voltage knee s_k and wastes HBM capacity, losing 1.21-1.46x), datasheet/MFU linear models (dies: 21-42% power/clock MAPE and misranks 59% of 64-GPU cases)
dark: tight static caps starve throughput and miss SLAs, while leaving workloads uncapped violates the shared power budget 37% of the time on 4P+4D serving at 0.75x budget
turn: rootless 20 ms amd-smi telemetry fits phase power to 0.9% (MI325X) / 6.8% (MI355X) MAPE, and a throttle-counter split drops all 75 capped MI355X rates to 1.5% mean error with zero refit (measured in §7)
tags: ❶ Phase-level board-power & thermal model  ❷ Joint (N, c, P) planner + 3 s live controller  ❸ Power-aware KernelForge (time vs EDP)
release: MI355X 8-GPU training 1.21-1.46x vs fewer GPUs @TBP (1.15-1.24x vs uniform @40%); 8xMI325X serving meets 6/6 SLAs (1.07-1.76x in 5/6); 64-GPU projected sweep median 1.18x (1.46x @40%, max 2.80x); KernelForge 1.17x faster & -22% energy/call
url: https://arxiv.org/abs/2612.35957
-->

# Power replaces GPUs as the binding limit
%% beat: hook
![Node power envelope shared by CPUs, NICs, switches, and 8 GPUs under budget B](figures/d2_01_hook.png){right 55%}
- Megawatt racks cap **total power B**, not GPU count
- CPUs, NICs, switches, and PSU draw fixed overhead
- Operators must choose **GPU count N, cap c, layout P**
- Naive equal caps or TBP guesses waste throughput
<!-- notes: 现在大模型集群最大的瓶颈正从 GPU 数量转向机柜供电上限 B。看右侧节点示意：MI325X 单卡 TBP 为 1000W，MI355X 达到 1400W，除此之外双路 CPU、主机、9 张网卡和交换机还要吃掉固定功耗，PSU 转换效率约 0.94。因此工程上必须协同决定启用多少张卡 N、每卡设多大功耗上限 c，以及如何排布任务 P。 -->

# 1.46x higher throughput under 40% power cap
%% beat: stakes
%% big: 1.46×
%% sub: MI355X training gain (40–70% TBP vs fewer GPUs @TBP) & 64-GPU serving median at 40% cap
%% source: Raina et al. (AMD), arXiv:2612.35957v1 — MI325X/MI355X ROCm 7 (64-GPU serving is projected)

# Running example: 8-GPU node G0-G7 under budget B
%% beat: background
![8-GPU node G0-G7 split into cool front zone G0-G3 and warm rear zone G4-G7 under budget B](figures/d2_02_bg_toy.png){full}
<!-- notes: 这是全篇沿用的运行示例：一台 8 卡节点 G0 到 G7 共享总功耗预算 B。冷空气从左侧吹入，蓝色虚线框里的前置 4 张卡 G0 到 G3 进风较凉；经过散热后变成热风吹向右侧，红色虚线框里的后置 4 张卡 G4 到 G7 环境温度更高。无论同步训练还是分离式 P/D 推理，所有卡的功耗加主机开销都不能超过 B。 -->

# Board power blends 5 phases and 4 terms
%% beat: background
![Left: Fwd, Bwd, All-Red, Opt, Idle phases; Right: P_idle + phi*g(s)*(core+mem) + rate-scaled HBM/link](figures/d2_03_bg_phases.png){full}
<!-- notes: 单卡板级功耗不是常数。左图展示训练步内的 5 个阶段：前向、反向、All-Reduce、优化器和空闲等待（推理则是 1 秒内的混合窗口），每个阶段的主频 s 和活动率 u 都不同。右图给出物理分解：静态空闲功耗、随电压频率超线性缩放的核心与显存项，以及按执行速率缩放的 HBM 与互联项，全部可通过免 root 的 20 毫秒 amd-smi 采集。 -->

# Static uniform caps ignore heat and SLA slack
%% beat: suitor
![All 8 GPUs G0-G7 assigned equal cap B/8 regardless of airflow or P/D role](figures/d2_04_suitor_uniform.png){right 55%}
- Assigns identical `B / 8` Watts to every GPU
- Warm rear GPUs throttle below cool front GPUs
- !!Decode misses TPOT SLA in 4 of 6 cases!!
- Prefill keeps slack while decode starves
<!-- notes: 第一个常见做法是静态均分功耗，给 G0 到 G7 每张卡一律设 B/8 的上限。看起来最省事，但它完全无视两种不对称：物理上后置热卡 G4 到 G7 更容易先撞温控降频，拖慢全员同步；业务上推理的 prefill 和 decode 压力完全不同，导致 6 组受限测试里有 4 组直接击穿 TPOT 延迟 SLA。 -->

# Fewer GPUs at full TBP waste efficiency
%% beat: suitor
![4 GPUs G0-G3 run at 100% TBP while G4-G7 sit idle](figures/d2_05_suitor_fewer.png){right 55%}
- Packs workload onto fewer GPUs at `100% TBP`
- Operates above voltage knee `s_k` (high W/token)
- !!Leaves HBM and silicon on G4-G7 dark!!
- Loses `1.21–1.46×` vs more capped GPUs
<!-- notes: 第二个做法是少开几张卡、让它们跑满 100% TBP。如图上 G0 到 G3 满血运行而 G4 到 G7 全部闲置。问题是 GPU 高频段处于电压功耗曲线的陡峭区，为了最后一点主频要付出极高功耗，既浪费了闲置卡的 HBM 容量，又拉低了每瓦吞吐，在 MI355X 训练上比多卡限频慢了 1.21 到 1.46 倍。 -->

# Spec and MFU models miss the power knee
%% beat: suitor
![Schematic linear datasheet line vs true superlinear s^gamma curve bending sharply above knee s_k](figures/d2_06_suitor_spec.png){right 55%}
- Assume linear power scaling from TBP or MFU
- Ignore superlinear `g(s) = s^gamma` above knee `s_k`
- !!21–42% train MAPE; wrong in 59% of 64-GPU cases!!
- Misrank GPU count `N` and power cap `c`
<!-- notes: 第三个做法是拿厂商规格书 TBP 或线性 MFU 公式来拍脑袋做规划。图中虚线是模型假设的线性关系，实线才是真实的 s^gamma 超线性曲线：越过拐点 s_k 后略微降频就能省下大量功耗。线性模型看不见这个拐点，也看不见通信等待，导致训练预测误差高达 21% 到 42%，在 64 卡推演中 59% 的场景甚至不如默认配置。 -->

# Villain: power knees, heat skew, and phase shift
%% beat: villain
![Three root causes: voltage-clock knee s^gamma, thermal asymmetry G0-G3 vs G4-G7, and compute vs comm phase shifts](figures/d2_07_villain.png){full}
> Static spreadsheets fail because ==nonlinear board physics & node asymmetry== move the optimal `(N, c, P)`
<!-- notes: 把问题根源归结为三个叠加的结构性因素。左边是芯片物理：拐点以上功耗按 s^gamma 飙升（gamma 在 1 到 4 之间），降一点频能省很多瓦。中间是机箱热分布：冷风区 G0 到 G3 与热风区 G4 到 G7 温度上限余量不同，导致同预算下真实主频分化。右边是负载相位：计算、HBM 和通信等待的功耗比相差悬殊，固定 TBP 调优的 kernel 一旦限频就会撞墙。 -->

# Dilemma: starve throughput or break budget B
%% beat: dark
![Left: over-tight cap gives zero violations but starved throughput; Right: uncapped spikes trip budget B](figures/d2_08_dark.png){full}
<!-- notes: 这形成了一个棘手的运维两难。左图面板 a：如果保守地死锁低功耗上限或少开卡，虽然零违约，但后排慢卡拖累整步同步、闲置卡浪费显存，吞吐和 SLA 双双受损。右图面板 b：如果为了保性能放开功耗限制，重计算阶段瞬间冲到 TBP，实测在 0.75 倍预算的 4P+4D 推理中会有 37% 的时间击穿共享功耗红线。 -->

# Default fits miss lowered caps by 22%
%% beat: observation
![(a) Default-limit fit error 22% on MI325X and 11% on MI355X vs 3.1%/4.0% after refit; (b) clock-limit proxy error 1.8% prefill, 2.7% GEMM vs 14% mem/fab high](figures/d2_chart_obs.png){full}
<!-- notes: 第一个实测发现来自表 2 的降功耗扫描。左图面板 a 显示，仅用默认功耗上限拟合出的模型，外推到更低功耗时 MI325X 平均误差达 22%（且 16 个点里有 5 个无法到达），MI355X 平均误差 11%（最大 52%）；补充低压段重拟合后分别降到 3.1% 和 4.0%。右图面板 b 揭示了原因：固定低显存与网络频率时核心扫频误差仅 1.8% 到 2.7%，一旦放任它们浮动，误差就飙升到 14%。 -->

# Rear warm GPUs hit thermal bounds first
%% beat: observation
![Thermal bound Eq. 5 separating front cap-bound G0-G3 from rear thermally limited G4-G7](figures/d2_09_obs_thermal.png){right 55%}
- Eq. 5: `P_therm = (T_max - T_inlet) / R_th`
- Correctly flags active bound on **7/7** limited GPUs
- Mean power error: **5.2%** (up to 10% high)
- Explains within-node clock drift under equal caps
<!-- notes: 第二个实测发现聚焦节点内部热不对称。这张示意图把前置 4 张进风较凉的 G0 到 G3 与后置 4 张排风较热的 G4 到 G7 并排对比：同样功耗预算下，前排受限于电源上限，而后排率先撞上最高结温 T_max 触发温控降频。论文用公式 5 的热阻模型在全部 7 张受限卡上 100% 识别出真实瓶颈，功耗平均误差 5.2%。 -->

# Insight: fit board physics, co-plan (N, c, P) and kernels
%% beat: insight
![Before: linear TBP/MFU -> equal caps -> TBP-only kernels vs Ours: NNLS fit -> (N,c,P)+3s cap -> EDP/time kernels](figures/d2_10_insight.png){full}
> ==Power-aware closed-loop planning== turns nonlinear board curves into a knob instead of a surprise
<!-- notes: 核心洞察是把非线性功耗曲线从“意外干扰”变成“规划变量”。左侧是传统断开式流程：线性公式拍出均分上限，kernel 只按满血 TBP 调优，互不感知。右侧是本文闭环方案：先用 NNLS 拟合真实的 P(s) 曲线，再联合求解卡数、非对称上限与布局 (N,c,P) 并辅以 3 秒动态控压，最后让 KernelForge 面向受限主频重选算子并把 (tau, phi) 反馈给规划器。 -->

# Three challenges for power-aware LLM clusters
%% beat: challenges
- ❶ Predict clock `s` and power `P` across caps & heat → ==Phase-Level Board-Power Model==
- ❷ Beat uniform caps under lockstep & SLA bursts → ==Joint (N, c, P) Planner + 3 s Controller==
- ❸ Avoid power-hungry tiles under capped clocks → ==Power-Aware KernelForge (Time vs EDP)==

# Closed-loop architecture on AMD Instinct GPUs
%% beat: overview
![Telemetry -> 1 Board-Power Model -> 2 Capacity Planner -> 3 s Cap Controller -> G0-G7 Execution <-> 3 KernelForge](figures/d2_11_overview.png){full}
<!-- notes: 这是完整的闭环系统架构。上方左侧从节点采集免 root 的 20 毫秒 amd-smi 遥测，送入徽章 1 的板级功耗模型做 NNLS 拟合；接着徽章 2 的容量规划器搜索最优 (N, c, P)，交给黄色 3 秒运行时控制器按实时锚定因子 phi 动态分配每卡功耗上限。下方右侧绿色徽章 3 的 KernelForge 用 6 秒回放挑选省能或稳态更快的 kernel，并把 (tau, phi) 实时回传给规划器。 -->

# ❶ Linear formulas break across knees and mem clocks
%% beat: quest
![Three nonlinear effects: voltage knee s^gamma, wait/comm phase mix, and MI325X variable mem clock lambda](figures/d2_12_q1_prob.png){full}
<!-- notes: 细看挑战一的建模难点。左框：越过拐点 s_k 后电压随主频陡升，功耗不再正比于频率。中框：遇到 All-Reduce 或 decode 等待阶段，核心活动率降低但 HBM 与互联项仍在耗电。右框：MI325X 的显存频率比例 lambda 会在 0 到 1 间动态变化，反过来拉动核心功耗。因此必须同时预测给定主频的功耗 P(s) 和给定上限的主频 s(P)。 -->

# ❶ Phase-level NNLS model with throttle-counter split
%% beat: mechanism
![Step 1: collect rootless 20 ms amd-smi clock/cap sweeps](figures/d2_13_q1_mech_s1.png){full}
--
![Step 2: NNLS fit over gamma from 1 to 4 with timing and power component terms](figures/d2_13_q1_mech_s2.png){full}
--
![Step 3: invert P(s) under min(cap, s_max, P_therm) and split throttle counters](figures/d2_13_q1_mech_s3.png){full}
> Throttle-counter split separates power-cap vs thermal/clock limits with **zero refit**
<!-- notes: 挑战一分三步建模。第一步免 root 采集 20 毫秒 amd-smi 扫描轨迹，覆盖核心频率和 MI325X 显存档位。第二步对 gamma 在 1 到 4 之间做非负最小二乘 NNLS 拟合，拆出核心、显存、HBM 和互联四个物理系数。第三步在功耗上限、最高主频和公式 5 热限制三者取最小并反解主频；借助节流计数器区分限压与温控后，无需重拟合即可把 75 个受限点压到 1.5% 误差。 -->

# ❷ Equal caps stall lockstep steps on warm GPUs
%% beat: quest
![G0-G3 finish early and wait at collective barrier for throttled rear GPUs G6-G7](figures/d2_14_q2_prob.png){full}
<!-- notes: 来看挑战二。在同步训练的运行示例里，即使 8 张卡拿到一模一样的功耗上限，蓝色冷风区 G0 到 G3 算完后也只能干等；红色热风区里的后排卡 G6 和 G7 因为撞到热墙或更早降频，成了最慢木桶短板，把整次 All-Reduce 集合通信全部卡死。推理场景同样如此：给仍有余量的 prefill 卡硬分配和 decode 一样的低上限，就会拖垮 TPOT。 -->

# ❷ Joint (N, c, P) planner and 3 s controller
%% beat: mechanism
![Step 1: enumerate active GPU count N, per-GPU caps c, and layout P with M/D/1 SLA bound](figures/d2_15_q2_mech_s1.png){full}
--
![Step 2: anchor live board power via phi and assign asymmetric caps (e.g., 7 GPUs or 2P@70%, 4D@75%)](figures/d2_15_q2_mech_s2.png){full}
--
![Step 3: 3 s runtime cap controller shifts Watts toward tight pool while staying within budget B](figures/d2_15_q2_mech_s3.png){full}
> Includes host overhead (`2×360W` CPUs + `800W` host + `9×25W` NICs) / `0.94` PSU + `1500W/64` switch
<!-- notes: 挑战二拆成离线规划与在线控制三步。第一步枚举 GPU 数量 N、每卡上限 c 和布局 P，同时计入双路 CPU、主机、网卡、PSU 与交换机功耗，并用 M/D/1 队列上界 u* 约束推理 SLA。第二步用实时比例系数 phi 锚定当前负载，输出非对称方案（例如 40% 预算下训练挑 7 张卡，或推理配 2P@70%、4D@75%）。第三步由 3 秒控制器按实时负荷腾挪瓦数，确保不越界。 -->

# ❸ KernelForge switches objective under capped regimes
%% beat: mechanism
![Step 1: TBP-tuned latency kernels pick power-hungry tiles; short benchmarks miss steady state](figures/d2_16_q3_mech_s1.png){full}
--
![Step 2: >=50% capped optimizes sustained time else EDP; 6 s replay discards 2 s warmup and feeds (tau, phi)](figures/d2_16_q3_mech_s2.png){full}
> Capped trigger: `P_full >= 0.9 P_TBP` or `s < 0.995`; feeds `(tau, phi)` back to planner
<!-- notes: 挑战三改进算子搜索工具 KernelForge。第一步指出旧做法只在满血 TBP 下追最快延时，而且短测漏掉热稳态，选出的 tile 在限频下立刻撞墙。第二步引入双模式目标：当预计满血功耗达到 TBP 的 90% 或主频跌破 0.995 即判定受限；超过一半时间受限时直接优化稳态耗时，否则最小化能量延迟积 EDP。每次 6 秒回放丢弃前 2 秒热身读能耗表，再把 (tau, phi) 喂回规划器。 -->

# Putting it together on 8-GPU node G0-G7
%% beat: together
![Closed-loop trace on G0-G7: 1 fit model -> 2 plan (N,c,P) -> 2b 3s controller -> 3 KernelForge feedback (tau, phi)](figures/d2_17_together.png){full}
<!-- notes: 把三个组件在 8 卡节点 G0 到 G7 上串起来走一遍。步骤 1 通过 20 毫秒免 root 遥测分别标定冷风区和热风区功耗模型；步骤 2 联合规划出非对称上限或主动少开 1 张慢卡，避免木桶效应；步骤 2b 的 3 秒控制器在突发请求下动态转移功率，严守总预算 B；步骤 3 的 KernelForge 在稳态回放中重挑算子，并将新的 (tau, phi) 闭环送回规划器继续优化。 -->

# Evaluation setup: MI325X and MI355X on ROCm 7
%% beat: setup
- **Hardware**: MI325X (`1000W`, `256GB`, `6.0 TB/s`) · MI355X (`1400W`, `288GB`, `8.0 TB/s`)
- **Stack**: ROCm 7, Megatron-LM (`24` recipes), rootless `amd-smi` (`20 ms`)
- **Workloads**: Qwen3-4B/8B/14B/32B/235B, Llama-3.1-70B, DeepSeek-V2/V3, Mixtral-8x22B
- **Scale**: measured `8`-GPU capped train & serve; `64`-GPU serving **projected** (`396` cases)

# Phase fit cuts power and clock MAPE sharply
%% beat: result
![Table 1 held-out MAPE: MI325X train power 0.9% vs 21.1% spec / 10.0% MFU; train clock 5.0% vs 42.4% spec; serve power fit+S 13.7%](figures/d2_chart_model.png){full}
> Second set (9+9 runs incl. DeepSeek-V2/V3, Qwen3-235B): power `2.4%`/`9.2%`, clock `5.4%`/`8.6%`
<!-- notes: 这是表 1 的留出集误差对比（越低越好）。左图看训练功耗：MI325X 上规格书误差 21.1%、MFU 10.0%、TBP 2.5%，而分阶段拟合压到仅 0.9%；MI355X 也从规格书的 21.7% 降到 6.8%。右图看训练主频和推理功耗：MI325X 训练主频误差从 42.4% 猛降到 5.0%，加上 S 项后推理功耗降到 13.7%。另一组含 DeepSeek-V3 和 Qwen3-235B 的验证也保持一致精度。 -->

# Training plans beat fewer GPUs by 1.21–1.46x
%% beat: breakdown
![(a) MI355X 8-GPU speedup: 1.21-1.46x vs fewer GPUs, 1.09-1.14x init vs uniform @40%, 1.15-1.24x after re-plan; (b) 24 Megatron recipes 4.6% vs 35% naive; 75 pts throttle split 1.5%](figures/d2_chart_train.png){full}
> External check: MLPerf Llama-2-70B MI355X 1400W→1000W drops `16–18%` vs `12–25%` predicted
<!-- notes: 这是受限训练的核心收益。左图面板 a 展示 MI355X 八卡跑 Qwen3-4B/8B/14B：在 40% 到 70% TBP 下，本方案比少开卡满血跑快 1.21 到 1.46 倍；在 40% 极限预算下初始选 7 张卡就比均分 8 卡快 1.09 到 1.14 倍，重规划后扩大到 1.15 到 1.24 倍。右图面板 b 显示 24 个 Megatron 配方限频误差仅 4.6%（朴素缩放 35%），节流计数器拆分后 75 个点平均误差仅 1.5%。 -->

# Serving meets 6/6 SLAs; 64-GPU median 1.18x
%% beat: result
![(a) 64-GPU projected sweep median gains: 1.02x@85%, 1.06x@70%, 1.25x@55%, 1.46x@40%, 1.18x all; (b) 8xMI325X Qwen3-8B meets 6/6 SLAs vs uniform 2/6](figures/d2_chart_serve.png){full}
> 3 s controller on 4P+4D (0.75× budget): violations drop **37% → 0%** at `1.00–1.01×` uncapped rate
<!-- notes: 再看推理与集群规模表现。左图面板 a 是 64 卡、13 个模型共 396 组场景的推演结果（注意标为 projected）：预算越紧收益越大，40% 预算中位提速达 1.46 倍，全局中位 1.18 倍（最高 2.80 倍），而规格书模型在 59% 场景里反而劣于默认配置。右图面板 b 是 8 卡 MI325X 实测：均分上限在 4/6 场景击穿 20 ms SLA，本文规划 6/6 全部达标且在 5/6 领先 1.07 到 1.76 倍。 -->

# KernelForge gains 1.17x; TP power gap remains
%% beat: overhead
![(a) KernelForge MI355X decode kernel: 1.17x faster and 0.78x energy (-22%); (b) pre-anchor serve MAPE: DP 8.9% vs TP 35.4%](figures/d2_chart_limits.png){right 55%}
- MI355X decode kernel: **1.17× faster**, **-22% energy/call**
- Pre-anchor TP serving MAPE hits **35.4%** (vs `8.9%` DP)
- Cause: collective all-reduce wait skews idle/active ratio
- Live `phi` anchoring mitigates drift at runtime
<!-- notes: 最后看算子调优和模型短板。左图面板 a 是 MI355X 上的 KernelForge 实测：切换到能耗感知目标后，解码算子比库函数快 1.17 倍，单次调用能耗降低 22%。右图面板 b 坦诚展示了未锚定前推理模型的误差盲区：数据并行 DP 误差只有 8.9%，但张量并行 TP 飙升到 35.4%，原因是频繁的 All-Reduce 等待扭曲了核心活动率，需要靠在线锚定系数 phi 兜底。 -->

# Evaluation boundaries: what is not shown yet
%% beat: limits
- **Vendor scope**: AMD Instinct MI325X/MI355X only; no NVIDIA H100/B200/GB200
- **Scale**: capped training is single-node `8`-GPU; `4`-node cluster tests clock limits only; `64`-GPU serve is **projected**
- **Physics ignored**: leakage, neighbor heat coupling, fast transients, concurrent kernels
- **Artifacts**: extends AMD projectors + KernelForge; no standalone new repo URL

# Summary
%% beat: summary
- Power walls replace GPUs; TBP/MFU models miss knees & heat
- ==Power-aware planning==: ❶ NNLS model, ❷ `(N,c,P)` + 3 s cap, ❸ KernelForge
- Train **1.21–1.46×**, serve **6/6 SLAs** (`64`-GPU proj. **1.18×**), kernel **1.17× / -22% J**
- `arxiv.org/abs/2612.35957` · Questions?
%% qr: https://arxiv.org/abs/2612.35957
