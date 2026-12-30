---
title: "FP32-Direct Quantization & FSDP2 All-Gather Without BF16 Intermediate"
authors: "Pretraining Infra Survey (Source: ByteDance-Seed/VeOmni PR #1708)"
affiliations: "VeOmni · QAT / DeepGEMM / TorchAO · FSDP2 + Blackwell SM100"
venue: "Industrial Pretraining Infra Landscape (2026)"
url: "github.com/ByteDance-Seed/VeOmni/pull/1708"
theme: light
font: FreeSans
accent: "#1F4E79"
problem: "#C00000"
good: "#2E7D32"
page_numbers: true
minutes: 10
---

<!-- story:
plot: P5 root-cause detective (+ P1 indictment of BF16 intermediate cast)
mcguffin: "FP32-direct low-precision all-gather"
villain: BF16 intermediate rounding deadband paired with RTZ scale-cliff divisors and fragmented per-op FSDP2 wrappers
bar: keep Step-0 quantized weights bit-identical to FP32 export while eliminating deadband stalling and halving FSDP2 wire traffic
pain: 2x-8x redundant FSDP2 wire bytes plus BF16 deadband rounding and Step-1 E8M0 scale flips at 6.0*2^k and 448.0*2^k cliffs
suitors: naive FP32 all-gather without quantization (dies: 4 bytes/elem = 2x BF16 / 8x packed MXFP4 wire traffic), Shard(0)-only packed hook (dies: breaks default EP+FSDP Shard(1) copy-out and CPUOffloadPolicy)
dark: BF16 mixed precision introduces deadbands and scale cliffs, while Shard(1) rejects 4-bit views and CPU offload drops Python hooks
turn: quantizing FP32 shards directly with Even/RTNE divisors (7.0 MXFP4, 464.0 MXFP8) keeps Step-0 bit-exact, removes cliffs, and cuts payload 4x on Shard(0) and 2x on Shard(1) vs BF16 (verified on 2x GB200 & 16x H100)
tags: ❶ Quantize FP32 shards directly with anti-cliff divisors  ❷ Unify GatheredWeight across Shard(0/1) & CPU offload  ❸ Fix SM100 block_size=32 transpose & RL re-attach
release: bit-exact FP32 train-export parity, 4x/2x FSDP2 wire reduction, 58 DeepGEMM + 7 QAT tests pass on 2x GB200 (end-to-end training throughput speedup not measured yet)
url: https://github.com/ByteDance-Seed/VeOmni/pull/1708
-->

# FSDP2 mixed precision casts FP32 weights to BF16 before quantizing
%% beat: hook
![Legacy FSDP2 mixed precision casts FP32 master weights to BF16 before QAT or DeepGEMM](figures/d2_01_hook_fsdp2_quant.png){right 55%}
- FSDP2 unshards FP32 master weights in **BF16**
- QAT, DeepGEMM, and TorchAO quantize from that BF16 copy
- **7-bit BF16 rounding** adds a deadband and extra wire bytes

# BF16 rounding adds a deadband and 2x-8x wire overhead
%% beat: stakes
%% big: 2x - 8x
%% sub: extra FSDP2 all-gather payload bytes vs MXFP4 Shard(0) packed (0.5B) & Shard(1) (1.0B)
%% source: ByteDance-Seed/VeOmni PR #1708 (QAT, DeepGEMM, TorchAO; end-to-end step speedup not measured yet)

# Running example: 2-rank FSDP2 + EP with FP32 master W
%% beat: background
![Running example: Rank 0 and Rank 1 hold FP32 master W shards under Shard(0/1) and CPUOffloadPolicy](figures/d2_02_bg_toy.png){full}
<!-- notes: 这是全篇沿用的运行示例。两张卡 Rank 0 和 Rank 1 在 FSDP2 与 EP 并行下各自维护 FP32 主权重分片：行切分 Shard(0) 时为 64x256，默认 EP+FSDP 列切分 Shard(1) 时为 128x128，并可能开启 CPUOffloadPolicy 或经历 RL 的 model.cpu() 卸载重载。聚合后的权重分别流向绑定了 VeomniOp 的 QAT、DeepGEMM、TorchAO 以及 DeepSeek-V4/V4.1 导出器。 -->

# Uncompressed FP32 all-gather avoids rounding at 2x-8x wire cost
%% beat: suitor
![Suitor 1: uncompressed FP32 all-gather sends 4 bytes/elem across the wire](figures/d2_03_suitor_fp32_ag.png){right 55%}
- Sending raw FP32 avoids BF16 rounding
- All-gather ships **4 bytes/elem** across interconnect
- !!2x BF16 traffic and 8x packed MXFP4!! for bits GEMM discards
<!-- notes: 第一种朴素做法是在 FSDP2 all-gather 阶段直接发送未压缩的 FP32 主权重。这确实绕开了 BF16 的 7 位尾数截断，但每元素 4 字节的传输量是 BF16 的两倍、更达到打包 MXFP4 负载的八倍，把宝贵的跨卡互联带宽浪费在低精度矩阵乘即将丢弃的尾数位上。 -->

# Shard(0)-only packed 4-bit hook breaks default EP+FSDP Shard(1)
%% beat: suitor
![Suitor 2: Shard(0)-only packed 4-bit nibbles fail FSDP2 Shard(1) copy-out and CPU offload](figures/d2_04_suitor_shard0.png){right 55%}
- Packing 4-bit nibbles halves last dim (in // 2)
- Default ep_size > 1 + FSDP2 shards experts along **Shard(1)**
- !!Packed shape mismatches FSDP2 copy-out!! and drops offload hooks
<!-- notes: 第二种做法是把权重在本地先压成 4-bit 紧致字节再收集，但它只适用于沿第 0 维切分。在 VeOmni 默认的 EP+FSDP 布局中，三维专家权重沿输入维 Shard(1) 切分，原生 PyTorch FSDP2 的拷贝拼接逻辑直接按原始尾维尺寸切片，导致半字节张量报错；同时 CPUOffloadPolicy 的设备搬运还会丢掉普通 Python 属性挂钩。 -->

# Villain: BF16 deadband, scale cliffs, and fragmented wrappers
%% beat: villain
![Villain: BF16 rounding deadband, 6.0/448.0 scale cliffs, and 4 fragile tensor wrappers](figures/d2_05_villain.png){full}
> Neither FSDP2 nor low-precision GEMMs are broken: ==BF16 rounding, cliff divisors, and 4 wrappers== break parity
<!-- notes: 真正的根因是三条链路上的隐性失配：首先，BF16 中间转换的截断死区吞掉了微小的 AdamW 更新；其次，6.0 与 448.0 的整除尺度边界让 Step-0 处于临界点的块在第一步就倍增 E8M0 指数；最后，四个互不兼容的聚合张量包装类在 RL 卸载循环里发生引用环泄漏并拒绝 Shard(1) 与编译优化。 -->

# Dilemma: BF16 freezes updates while Shard(1)/offload reject hooks
%% beat: dark
![Dark dilemma: (a) BF16 + 6.0 cliff drifts from export vs (b) FP32 AG bloats wire and Shard(1) fails](figures/d2_06_dark_dilemma.png){full}
<!-- notes: 这让低精度训练陷入两难。面板 a 显示，保留 BF16 中间层与 6.0 除数会让训练与 FP32 权重导出失真并在第一步发生海量尺度跳变；面板 b 显示，退回全量 FP32 收集会翻倍带宽消耗，而仅支持 Shard(0) 的压缩挂钩又会直接撞碎默认 EP+FSDP 布局和 CPU 卸载。 -->

# Midpoint divisors 7.0 & 464.0 keep Step-0 exact without cliffs
%% beat: observation
![Analytical UE8M0 scale thresholds: divisor 7.0 (MXFP4) and 464.0 (MXFP8) eliminate Step-1 cliffs](figures/d2_chart_scale_cliffs.png){right 55%}
- MXFP4 values sit in {3, 4, 6}*2^k; midpoint to 4*2 is **7.0**
- MXFP8 midpoint between 448 and 240*2=480 is **464.0**
- **Step-0 stays 100% bit-identical** while absorbing +eps
<!-- notes: 观察数值网格分布可以发现精确的数学解。在 MXFP4 中，最大可表示数 6.0 与下一档指数下的 4.0x2=8.0 之间，精确的最近偶数中点是 7.0；MXFP8 在 448 与 480 之间的中点则是 464.0。改用这两个反悬崖除数后，Step-0 已对齐的块 100% 比特级不变，而落入 (6, 7] 区间的微小优化器增量不会触发指数翻倍悬崖。 -->

# Insight: quantize FP32 shards directly into unified GatheredWeight
%% beat: insight
![Before: FP32 -> BF16 AG -> Quantize vs Ours: FP32 -> Direct Quantize (7.0/464.0) -> GatheredWeight](figures/d2_07_insight.png){full}
> ==FP32-direct low-precision all-gather== aligns train & export bit-for-bit at 2x-4x smaller payload
<!-- notes: 核心洞察是将量化前移到 all-gather 之前、直接吃进 FP32 主分片，并在收集端统一封装为 GatheredWeight。这样既彻底消除了 BF16 中间舍入死区、让 QAT 与导出器在比特级完全对齐，又把 MXFP4 在 Shard(0) 和 Shard(1) 下的有效载荷分别压到 BF16 的四分之一和二分之一。 -->

# Three challenges to make zero-BF16 FSDP2 universal
%% beat: challenges
- ❶ Eliminate BF16 deadbands & Step-1 scale cliffs across backends → ==FP32-Direct Quantizers==
- ❷ Support Shard(0/1), CPUOffloadPolicy, and torch.compile → ==Unified GatheredWeight==
- ❸ Fix SM100 block_size=32 codegen & RL offload re-attach → ==SM100 & Lifecycle Hooks==

# VeOmni zero-BF16 stack spans QAT, DeepGEMM, TorchAO, and RL
%% beat: overview
![Overview: FP32-Direct Quantizers (1) -> Unified FSDP2 All-Gather (2) -> SM100 & RL Lifecycle (3)](figures/d2_08_overview.png){full}
<!-- notes: 这是 PR #1708 在 VeOmni 中重构后的零 BF16 量化总览。左侧（挑战一）让 CUDA TileLang、ROCm Triton、DeepGEMM 与 TorchAO 直接接收 FP32 主权重并统一切换到 7.0/464.0 除数；中间（挑战二）通过单一 GatheredWeight、双布局 MXFP4 挂钩与 C++ 卸载子类打通 FSDP2 全链路；右侧（挑战三）修复 SM100 32x32 转置缺陷并支持 RL 周期重绑。 -->

# ❶ BF16 deadbands and 6.0 cliffs break Step-1 QAT parity
%% beat: quest
![Quest 1 problem: BF16 7-bit mantissa swallows 1e-4 updates and 6.0*2^k+eps doubles E8M0 scale](figures/d2_09_q1_problem.png){full}
<!-- notes: 先看挑战一在运行示例上的具体失效过程。左侧展示了 FP32 主权重发生 1e-4 微小更新后，经 BF16 中间截断直接退回 1.0 形成死区；右侧展示了 Step-0 处于 6.0 边界的块加上极小正扰动后，旧除数 6.0 立刻让 E8M0 尺度翻倍为 2^(k+1)，反而丢失低位有效精度。 -->

# ❶ Direct FP32 kernels and 7.0/464.0 divisors restore parity
%% beat: mechanism
![Quest 1 step 1: TileLang, Triton, DeepGEMM, and TorchAO consume FP32 shards directly](figures/d2_10_q1_mech_s1.png){full}
--
![Quest 1 step 2: apply Even/RTNE divisors 7.0 (FP4) and 464.0 (FP8) plus FTZ floor](figures/d2_10_q1_mech_s2.png){full}
--
![Quest 1 step 3: _apply_ckpt_quant_defaults aligns training QAT with DeepSeek-V4/V4.1 export](figures/d2_10_q1_mech_s3.png){full}
<!-- notes: 三步解决挑战一。第一步，TileLang 与 Triton 核直接读取 FP32 主分片，DeepGEMM 默认关闭 round_bf16，TorchAO 行级配方自动走 FP32 直传。第二步，所有 FP32 入口统一使用 7.0 与 464.0 反悬崖除数，并抬高 FP4 min_amax 下界防止全零块在 FTZ 下产生次正规数或 NaN。第三步，配置继承 _apply_ckpt_quant_defaults 自动读取检查点 block_size 与 scale_fmt，并与 DeepSeek-V4/V4.1 导出代码比特级对齐。 -->

# ❷ Shard(1), CPUOffloadPolicy, and RL cpu() break naive hooks
%% beat: quest
![Quest 2 problem: Shard(1) copy-out rejects 4-bit views, .to() drops __dict__, and ref cycles leak](figures/d2_11_q2_problem.png){full}
<!-- notes: 挑战二聚焦 FSDP2 工程落地的三大坑：其一，默认 EP+FSDP 的 Shard(1) 按原始尾维拷贝，拒绝半字节打包形状；其二，开启 CPUOffloadPolicy 时 FSDP2 调用 .to(device) 把普通张量上的 Python __dict__ 挂钩抹去；其三，旧版四个独立包装类对局部权重持有强引用，在 RL model.cpu() 往返中泄漏显存。 -->

# ❷ Offload subclass, dual-layout MXFP4 & GatheredWeight unify AG
%% beat: mechanism
![Quest 2 step 1: C++ _CPUOffloadAllGatherShard preserves hooks across .to() with weakref](figures/d2_12_q2_mech_s1.png){full}
--
![Quest 2 step 2: _MXFP4ExpertAllGather sends packed nibbles on Shard(0) and 1B E2M1 on Shard(1)](figures/d2_12_q2_mech_s2.png){full}
--
![Quest 2 step 3: 3-field GatheredWeight unifies fp32, mxfp4, fp8, and mxfp8 for torch.compile](figures/d2_12_q2_mech_s3.png){full}
<!-- notes: 看三步统一收集架构。第一步，_CPUOffloadAllGatherShard 基于 C++ _make_subclass 与 __torch_function__ 拦截 .to()、.pin_memory() 和 .narrow() 保留挂钩，并用 weakref.ref(local) 消除内存环泄漏。第二步，_MXFP4ExpertAllGather 在 Shard(0) 发送打包 4-bit 半字节，在 Shard(1) 则通过 Triton fp4_unpack_nibbles 展开为 1 字节 E2M1 码以适配原生 FSDP2 拷贝，并异步收集 scale_u8 后无损反量化为 BF16。第三步，三字段 GatheredWeight 暴露 bfloat16 视图统一支持 torch.compile 与激活卸载豁免。 -->

# ❸ Triton 3.6 SM100 dual-store bug and RL offload break naive rollout
%% beat: quest
![Quest 3 problem: Triton 3.6 SM100 corrupts QT row % 4 == 1 and RL model.cpu() detaches FSDP2 hooks](figures/d2_12b_q3_problem.png){full}
<!-- notes: 挑战三面对 Blackwell SM100 与强化学习场景下的两处失效：左侧显示，Triton 3.6 在 SM100 的 32x32 分块下如果同时写出量化张量 Q 和转置张量 QT，会直接损坏 QT 中 row % 4 == 1 的行；右侧显示，verl 等 RL 引擎反复进行 model.cpu() 与设备搬运时，原有的前向收集挂钩被剥离，且非均匀分片重置会引发形状冲突。 -->

# ❸ SM100 32x32 transpose fix and RL offload hook re-attach
%% beat: mechanism
![Quest 3 step 1: workaround Triton 3.6 SM100 dual-store bug via tiled transpose_fp8_weight](figures/d2_13_q3_mech_s1.png){full}
--
![Quest 3 step 2: reattach_low_precision_all_gather idempotently rebinds hooks after model.to()](figures/d2_13_q3_mech_s2.png){full}
<!-- notes: 挑战三补齐 Blackwell 与 RL 生命周期的最后一环。第一步，PR #1708 发现 Triton 3.6 在 SM100 上同时写出 Q 与 QT 会损坏 QT 中 row % 4 == 1 的行，因此改为先量化 Q 再调用字节精确的 tiled transpose_fp8_weight 核生成 QT，并全面支持 SM100 32x32 分块。第二步，针对 verl 等 RL 引擎反复调用 model.cpu()/to(device)，新增幂等的 reattach_low_precision_all_gather 并配合 reset_sharded_param() 保障非均匀分片安全。 -->

# Putting it together: zero-BF16 step from shard to export
%% beat: together
![End-to-end zero-BF16 flow: FP32 Shard -> Pre-AG Quant -> Post-AG GatheredWeight -> Compute & Export](figures/d2_14_together.png){full}
<!-- notes: 把全链路串起来：训练每步直接从支持 CPU 卸载和弱引用的 FP32 主分片出发，经由 7.0/464.0 反悬崖量化与 Shard(0/1) 自适应收集，在后段打包成兼容 torch.compile 的 GatheredWeight 喂给 QAT、SM100 DeepGEMM 或 TorchAO 计算，最后以 BF16 视图平滑走完 FSDP2 FP32 归约并保证检查点导出比特级一致。 -->

# Evaluation setup and measurement boundary
%% beat: eval_setup
- **Hardware**: 2x GB200 (SM100, torch 2.11, deep-gemm 2.8.2), 2x H20, 16x H100 (TP8 DP2 EP16)
- **Scope**: QAT/DeepGEMM parity, FSDP2 Shard(0/1) & CPUOffload, DeepSeek-V4.1-Flash-1017
- **Boundary**: **End-to-end training step-time speedup NOT measured yet**
- **Questions**: Q1 parity? (❶) · Q2 wire/offload? (❷) · Q3 SM100/RL? (❸)

# Verification and analytical wire cut (speedup N/A)
%% beat: result
![Analytical FSDP2 wire bytes per element and 2x GB200 hardware test pass counts](figures/d2_chart_wire_traffic.png){right 55%}
- Payload vs BF16: **4x smaller** Shard(0) (0.5B + scale), **2x smaller** Shard(1) (1.0B + scale)
- **2x GB200**: **58/58** DeepGEMM (3 SM90-skip) & **7/7** zero-BF16 QAT bit-parity pass
- **16x H100** DeepSeek-V4.1-Flash-1017 export passes; **step-time speedup NOT measured yet**
> Takeaway: Bit-exact parity & 2x-4x wire cuts verified; step speedup unmeasured.

# Summary
%% beat: summary
- **Pain -> Insight**: BF16 truncation & cliffs break parity; **FP32-direct quant** aligns train & export
- **❶ Direct FP32**: 7.0 / 464.0 divisors keep Step-0 bit-exact
- **❷ Unified AG**: Shard(0) **4x** / Shard(1) **2x** cut + CPUOffload + compile
- **❸ SM100 & RL**: 32x32 transpose fix + reattach (**step speedup N/A**)
- **Source**: github.com/ByteDance-Seed/VeOmni/pull/1708
%% qr: https://github.com/ByteDance-Seed/VeOmni/pull/1708

