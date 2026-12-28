---
title: "OmegaLoop: Towards Scalable Deep Looping in Language Models"
authors: "Jingbo Zhou, Huan Ma, Xinjiang Lu, Yihao Lv, Zhenghai Chen, Peixu Wang, Hua Wu, Haifeng Wang"
affiliations: "Baidu Large Model Frontier Research Department (arXiv:2612.35519v1, Dec 21, 2026)"
venue: "Pretraining Architecture & Infra Research Landscape (2026)"
url: "arxiv.org/abs/2612.35519"
theme: light
font: FreeSans
accent: "#1F4E79"
problem: "#C00000"
good: "#2E7D32"
page_numbers: true
minutes: 12
---

<!-- story:
plot: P1/P3 breaking the serial depth wall (turning internal looped states into dual-use states for prediction and parallel/speculative decoding)
mcguffin: "dual-use additive loop states via Cross-Loop Residual (CLR)"
villain: sequential same-position core chain forcing k* serial launches per token while discarding intermediate states s_t^(1..k*-1)
bar: scale 4.8B/0.46B-active MoE looping to effective depth 35 (k=4) while cutting per-token decode latency without quality collapse
pain: doubling depth k*=2 -> 4 raises sequential decode step latency from 4.485 to 7.974 ms (+78%), leaving k*=4 throughput at 15.7 tok/s
suitors: fixed-depth loop training (dies: leaves s(1) unsupervised and s(3,4) unseen by coda), LoopMax drafting (dies: bidirectional anchor breaks causal mask, mixed-depth KV tied to k*), PLT full recurrence shift (dies: drops same-position h_t^in identity refinement)
dark: deep loops (k=4) stall decoding serially, while shallow loops (k=1,2) leave effective-depth accuracy gains behind
turn: pre-norm CLR + stratified batch training (28,16,12,8 = 128 passes) enables monotonic NLL scaling (1.4068 -> 1.3508) plus ASD (4.41x tok/s) and SRP (2.84x latency speedup)
tags: ❶ Cross-Loop Residual (CLR)  ❷ Stochastic Loop Training  ❸ Aggressive Speculative Decoding (ASD)  ❹ Shift-Residual Parallel (SRP)
release: NLL 1.4068 -> 1.3508 (vs 1.4038 NoLoop); ASD 15.7 -> 69.3 tok/s (4.41x, 9.00 tok/rd); SRP 7.974 -> 2.808 ms (2.84x, <1% growth k*=2 -> 4)
url: https://arxiv.org/abs/2612.35519
-->

# Looping reuses one core to add depth cheaply
%% beat: hook
![Omega motif: Prelude L1 feeds Shared Core L2-L9 repeated k times into Coda O L10-L11 for depth D(k) = 1 + 8k + 2](figures/d2_01_hook_omega.png){right 55%}
- Shared MoE core repeats `k` times per token
- Effective depth scales as `D(k) = 1 + 8k + 2`
- Adds reasoning depth without extra layer weights

# Serial loops spike decode latency by 78%
%% beat: stakes
%% big: +78%
%% sub: step latency doubling k*=2 -> 4 (4.485 -> 7.974 ms); k*=4 drops to 15.7 tok/s without acceleration
%% source: Zhou et al., arXiv:2612.35519v1 (§5, 4K prompt, B=1)

# OmegaLM runs 11 physical layers up to depth 35
%% beat: background
![OmegaLM 11-layer running example: Prelude L1 CSA+SWA, Shared Core L2-L9 with CSA+SWA at L5/L9, Coda L10-L11](figures/d2_02_bg_arch.png){full}
> `4.8B` total / `0.46B` active LatentMoE, `H = 1,024`, separate KV cache per loop
<!-- notes: 这是全篇贯穿使用的运行示例：OmegaLM 物理上只有 11 层，总参数 4.8B，每 token 激活 0.46B。第 1 层是 Prelude，包含 CSA 加局部滑动窗口注意力；第 2 至第 9 层组成共享核心 F_theta，其中 L5 和 L9 带全局 CSA，其余为 SWA；最后第 10、11 层是 Coda O。核心循环 k 次时每轮保留独立 KV 缓存，等效深度从 11 层线性增长到 35 层。 -->

# Fixed-depth training leaves intermediate states unsupervised
%% beat: suitor
![Fixed-depth training at k_fix=2 supervises only s(2), leaving s(1) without loss and s(3,4) unseen by Coda O](figures/d2_03_suitor_fixed.png){right 55%}
- Only `s(k_fix)` receives supervision through Coda `O`
- Shallow state `s(1)` gets !!no direct loss!!
- Deeper loops `s(3), s(4)` stay unseen at test time
<!-- notes: 第一个常见基线方案是固定深度训练，比如始终固定跑两轮 k_fix=2。从左向右看，第一轮中间状态 s(1) 从未接入输出头 O，没有受到任何监督信号，因此不能胜任浅层早退检查；而第三、第四轮状态 s(3)、s(4) 在训练中从未出现，推理时强行加循环容易出现分布偏移和性能坍塌。 -->

# LoopMax breaks causality and depth flexibility
%% beat: suitor
![Two conflicts of LoopMax drafting: bidirectional anchor mask breaks causality and mixed-depth KV ties to one k*](figures/d2_04_suitor_loopmax.png){right 55%}
- Bidirectional anchor mask leaks across `x_t` and `m_1..m_M`
- Mixed-depth KV mixes `k*` prefix with `depth=1` drafts
- Locks acceleration to !!one target depth k*!!
<!-- notes: 第二个相关方案 LoopMax 试图用草稿模型加速循环推理，但图中展示了两个结构性冲突。第一，它在锚点 token x_t 和掩码块 m_1..m_M 之间使用双向注意力，破坏了因果约束，导致锚点无法参与正常预测。第二，它的 KV 缓存里混杂了 k* 深度的已提交前缀和深度为 1 的草稿，被迫绑定死在单一目标深度 k* 上。 -->

# PLT shifts the whole recurrence across tokens
%% beat: suitor
![PLT shifts prior token state s_(t-1)^(1) directly into token t, dropping same-position input h_t^in](figures/d2_05_suitor_plt.png){right 55%}
- Replaces current-token input `h_t^in` with `s_(t-1)^(1)`
- Loses same-position identity refinement pathway
- Weakens deep-loop quality gains (`1.3914 → 1.3900`)
<!-- notes: 第三个对比方案是并行循环 Transformer PLT，它试图把上一位置 token t-1 的隐藏状态直接搬运给当前位置 token t 以打破串行依赖。但图中红框指出，它把整个递归过程整体平移了，导致当前 token 的初始表示 h_t^in 丢失了原位恒等精炼通路。因此虽然获得了并行度，深层循环的质量收益几乎停滞。 -->

# Serial same-position loops stall per-token decoding
%% beat: villain
![Sequential core chain for k*=4: Prelude then 4 serial Core passes waiting on prior state before Coda O](figures/d2_06_villain.png){full}
> Every extra loop adds one full core launch while intermediate states go unused
<!-- notes: 真正卡住深层循环落地的反派，是图中这条同位置串行依赖链。当目标深度 k*=4 时，生成每一个 token 都必须等 Core pass 1 算完 s_t^(1)，再启动 pass 2、pass 3、pass 4，全部四轮串联执行后才能交给 Coda O 输出。不仅解码延迟随 k* 线性飙升，前三轮耗费算力算出来的中间状态也被白白丢弃，没有发挥预测或草稿作用。 -->

# Deep loops stall decoding; shallow loops lose quality
%% beat: dark
![Two-horned dilemma: (a) deep loops k=4 stall serially vs (b) shallow loops k=1 or 2 leave depth gains behind](figures/d2_07_dark_dilemma.png){full}
<!-- notes: 这把循环模型逼入两难。看左侧分支 a，如果为了更高的精度和更低的 NLL 选择 k=4 深层循环，每多加一轮就要串行多付一次完整 8 层核心计算，解码延迟难以接受。看右侧分支 b，如果为了低延迟停在 k=1 或 k=2 浅层，又白白放弃了循环架构带来的等效深度红利，也没有推理时按需调节深度的灵活性。 -->

# Multi-depth looping cuts NLL past NoLoop
%% beat: observation
![Line chart of validation NLL across k=1..4: OmegaLoop drops from 1.4068 to 1.3508 vs NoLoop 1.4038 and Fixed CLR-loop2 1.3433](figures/d2_chart_nll.png){right 60%}
- `100B` single ckpt: **1.4068 → 1.3627 → 1.3527 → 1.3508**
- Passes `NoLoop` (`1.4038`) at `k=2` (`+0.0029` at `k=1`)
- Fixed `CLR-loop2` hits `1.3433` at its single depth
<!-- notes: 在 100B token 上训练后，这张验证 NLL 曲线揭示了关键现象：只要把所有深度 k=1 到 4 都纳入监督，单一 OmegaLoop 检查点的 NLL 从 k=1 的 1.4068 单调下降到 k=4 的 1.3508，在 k=2 就显著越过了虚线 NoLoop 基线的 1.4038。不过也需注意红色菱形：专攻单一深度的固定 CLR-loop2 能做到 1.3433，说明灵活性和单点最优之间存在权衡。 -->

# Make every loop state useful for prediction and speed
%% beat: insight
![Before vs After: single-use loop states discarded until k* vs dual-use additive CLR states powering both ASD and SRP](figures/d2_08_insight.png){full}
> One additive form `s(k) = h_in + Σ r(j)` makes every loop state ==legible and composable==
<!-- notes: 论文的核心洞察就在于把中间循环状态从单用途改为双用途。左侧旧做法把 k* 之前的中间状态当作不可读的内部草稿，每个 token 都只能傻等到最后一轮。右侧新范式把每轮更新写成统一的加性残差 s(k) = h_in + sum r(j) 并在全深度监督，让中间状态同时支持两套加速：在 ASD 中充当无损浅层检查点，在 SRP 中允许跨位置并行批处理。 -->

# Four challenges to scale deep looped models
%% beat: challenges
- ❶ Keep states stable across loops → ==CLR==
- ❷ Train `k=1..4` at matched FLOPs → ==Stochastic Loop==
- ❸ Lossless decoding at any `k*` → ==ASD==
- ❹ Break serial core launches → ==SRP==

# CLR and stochastic training power ASD and SRP
%% beat: overview
![System overview: training recipe (1 CLR Updates, 2 Stochastic Loop) feeds two decoding paths (3 ASD Lossless, 4 SRP Parallel)](figures/d2_09_overview.png){full}
<!-- notes: 这是 OmegaLoop 的全景框架。左侧蓝色区域是统一的预训练配方：机制 1 用无参数外层残差 CLR 包裹 8 层核心，机制 2 用分层批次采样在零额外算力下覆盖 k=1 到 4。右侧绿色区域给出两条互补的解码路径：机制 3 的 ASD 可直接套用在同一个检查点上做无损投机加速；机制 4 的 SRP 则通过微调或重训输入偏移，把核心调用合并成一次并行执行。 -->

# ❶ CLR adds an unnormalized identity bypass
%% beat: mechanism
![CLR step 1: pass 1 wraps Core F with unnormalized weight-1 bypass producing s(1) = h_in + r(1)](figures/d2_10_q1_clr_s1.png){full}
--
![CLR step 2: pass 2 adds r(2) cleanly on top of s(1)](figures/d2_10_q1_clr_s2.png){full}
--
![CLR step 3: shared Coda O reads any state s(k) = h_in + sum r(j) with identity Jacobian term](figures/d2_10_q1_clr_s3.png){full}
> Zero loop-index params, zero gates: `s(k) = s(k−1) + F_θ(N(s(k−1)))`
<!-- notes: 逐步看机制一 CLR 的结构。第一步从 Prelude 传入 h_in，经过前置归一化 N 送入共享核心 F，输出残差 r(1) 后与未经归一化的 h_in 以权重 1 直接相加得到 s(1)。第二步同样重复核心并累加 r(2)，没有任何循环编号嵌入或额外门控参数。第三步展开可见 s(k) 等于 h_in 加所有 r(j) 之和，雅可比矩阵天然包含单位阵 I，让任意深度都能被共享 Coda O 直接读出。 -->

# ❷ Stratified batches train k=1..4 at matched FLOPs
%% beat: mechanism
![Stochastic Loop step 1: fixed-depth baseline B=64 runs all sequences at k=2 for 128 core passes](figures/d2_11_q2_stoch_s1.png){full}
--
![Stochastic Loop step 2: stratified batch assigns (28, 16, 12, 8) sequences to k=1..4 summing to exact 128 passes](figures/d2_11_q2_stoch_s2.png){full}
> `28×1 + 16×2 + 12×3 + 8×4 = 128` core passes (exact match to `64×2`)
<!-- notes: 看机制二如何在零额外计算下训练多深度。第一步是固定深度基线：一个 batch 有 64 条序列，全部跑 k=2，总共 128 次核心前向，只有深度 2 收到损失梯度。第二步把同一批 64 条序列按分层配额拆分：28 条跑 k=1、16 条跑 k=2、12 条跑 k=3、8 条跑 k=4，每步随机打乱。加权求和正好 28+32+36+32=128 次核心调用，FLOPs 完全持平且全深度都有监督。 -->

# ❸ ASD checks at d=1 and verifies jointly at k*
%% beat: mechanism
![ASD step 1: 1-loop MTP drafter (+0.70% params) drafts M=12 mask tokens reading pass-1 KV only](figures/d2_12_q3_asd_s1.png){full}
--
![ASD step 2: shallow check at d=1 chains up to n=4 blocks and saves pre-coda states s(1)](figures/d2_12_q3_asd_s2.png){full}
--
![ASD step 3: joint deep verification resumes from saved s(1) for d+1..k* in one causal pass](figures/d2_12_q3_asd_s3.png){full}
> Sequential core passes drop from `n·k* = 16` to `n·d + (k* − d) = 7` (`d=1, n=4, k*=4`)
<!-- notes: 逐步看机制三 ASD 如何修补 LoopMax。第一步挂载仅 33.5M 参数（占比 0.70%）的单循环 MTP 草稿器，使用因果锚点和统一第 1 轮 KV 缓存一次提出 M=12 个候选 token。第二步在浅层 d=1 上链式校验，若连续匹配 c>=4 则继续扩展（最多 n=4 块），并缓存 pre-coda 状态 s(1)。第三步从 s(1) 一次性续跑第 2 至 k* 层联合验证，串行核心调用从 16 次骤降至 7 次，输出完全无损。 -->

# ❹ SRP shifts inputs and keeps same-pos adds
%% beat: mechanism
![SRP step 1: cached states from position t-1 sit beside one batched core call for token t](figures/d2_13_q4_srp_s1.png){full}
--
![SRP step 2: diagonal shift feeds prior-token states b_k = s_(t-1)^(k-1) into all k*=3 core slots simultaneously](figures/d2_13_q4_srp_s2.png){full}
--
![SRP step 3: core outputs feed vertical same-position CLR residual adds so only adds stay sequential](figures/d2_13_q4_srp_s3.png){full}
> `ŝ_t^(k) = N_in(h̄_t^in + b̄_k)`, `s_t^(k) = s_t^(k−1) + r_t^(k)` — **1 batched F_θ call**
<!-- notes: 再看机制四 SRP 如何打破单步解码的串行墙。第一步左侧是已缓存的上一 token 状态，中间是为当前 token t 准备的批量核心调用槽位。第二步蓝色箭头将 t-1 时刻的第 0、1、2 轮状态同时作为偏移项 b_k 送入 t 时刻的第 1、2、3 轮输入，使全部 k* 次昂贵核心计算可以合并为一次批量调用。第三步绿色竖向通路保留同位置 CLR 残差相加，只剩极轻量的逐元素加法保持串行。 -->

# One recipe enables lossless ASD and parallel SRP
%% beat: together
![Putting it together: CLR + stratified batch pretraining branches into Path A lossless ASD (same ckpt) and Path B parallel SRP (retrained)](figures/d2_14_together.png){full}
<!-- notes: 合在一起看 OmegaLoop 的两条落地路线。左侧是统一的 100B token 预训练配方，依靠 CLR 恒等通路和分层批次训练出全深度可读的循环表示。到了部署侧，如果追求与原模型逐 token 一致的无损输出，走上方路径 A：在原检查点上加挂 0.70% 参数的 MTP 草稿器跑 ASD；如果追求极低的单步解码延迟，走下方路径 B：用 SRP 训练模式把每步核心调用合并为一次并行执行。 -->

# Evaluation trains 4.8B/0.46B MoE on 100B tokens
%% beat: setup
- **Model**: `4.8B` total / `0.46B` active LatentMoE, `11` layers, `B = 64`, `100B` tokens (`1` seed)
- **ASD cfg**: `MTP` stop-grad (`1.01x` train FLOPs), `d=1`, `M=12`, `η=4`, `n_max=4`, greedy
- **Q1** NLL & downstream · **Q2** ASD vs CLR · **Q3** SRP latency (`4K` prompt, `B=1`)
<!-- notes: 评测均围绕 4.8B 总参数、0.46B 激活的 LatentMoE 主干展开，训练 100B token，每配置单随机种子。ASD 的草稿器以 stop-grad 方式联合预训练，仅增加约 1% 训练算力。评测分三部分：验证 NLL 和五项下游任务均分对比固定深度专家模型，ASD 吞吐与接受长度对比，以及 4K 提示词、批大小 1 下的 SRP 单步解码延迟实测。 -->

# Downstream rises 1.15 pts from k=2 to k=4
%% beat: result
![Grouped bar chart comparing 5-task downstream macro avg for OmegaLoop vs fixed specialist CLR at k=2, 3, 4](figures/d2_chart_downstream.png){right 60%}
- OmegaLoop (`1` ckpt): **18.91 → 19.63 → 20.06%** (`+1.15` derived)
- Fixed `CLR-loop2`: `19.51%` (`+0.60` vs `k=2`)
- Fixed `CLR-loop4`: `21.00%` (`+0.94` vs `k=4`)
> Single flexible checkpoint trades `0.6–0.9` pts for multi-depth serving
<!-- notes: 在五项下游基准的宏平均得分上，单个 OmegaLoop 检查点随着推理循环次数从 k=2 增加到 k=3 和 k=4，得分从 18.91% 稳步提升到 19.63% 和 20.06%，派生增幅达 1.15 个百分点。作为对照，灰色斜线柱展示了只专攻单个深度的固定 CLR 模型：CLR-loop2 为 19.51%，CLR-loop4 为 21.00%。可见多深度灵活性以约 0.6 至 0.9 个点的精度为代价。 -->

# ASD reaches 4.41x speedup and 9.00 tok/round
%% beat: result
![Dual bar chart: ASD greedy decode throughput at k*=2 and k*=4, and accept length comparing CLR-loop4 vs OmegaLoop](figures/d2_chart_asd.png){right 60%}
- `k*=2`: `28.1 → 94.8 tok/s` (**3.37x**)
- `k*=4`: `15.7 → 69.3 tok/s` (**4.41x**), **9.00 tok/rd**
- `CLR-loop4*` (`67.73B` vs `100B` tok): `4.06 tok/rd` (`2.60x tok/s`)
> Lossless exact verification; FLOPs matched, though token count differs
<!-- notes: 这张双面板展示了 ASD 的无损投机加速效果。左图贪心解码吞吐量：在 k*=2 时从 28.1 跃升至 94.8 tok/s（3.37 倍），在深层 k*=4 时从 15.7 跃升至 69.3 tok/s（4.41 倍）。右图对比 k*=4 下的平均每轮接受长度：因为 OmegaLoop 的第 1 轮中间状态受过直接监督，接受长度高达 9.00 tok/rd，远超固定深度 CLR-loop4 的 4.06；但需留意后者仅训练了 67.73B token。 -->

# SRP flattens step latency for 2.84x speedup
%% beat: result
![Line chart of decode step latency at k*=2,3,4 comparing Sequential CLR (4.485 to 7.974 ms) vs SRP (2.781 to 2.808 ms)](figures/d2_chart_srp.png){right 60%}
- Sequential CLR: `4.485 → 6.231 → 7.974 ms` (**+78%** `k*=2→4`)
- SRP (parallel core): **2.781 → 2.792 → 2.808 ms** (**<1%** growth)
- At `k*=4`: **2.837x (2.84x)** faster; NLL **1.3435** vs `1.3465`
> Separately trained 100B ckpt (`4K` prompt, `B=1`); PLT ablation `1.3914 → 1.3900`
<!-- notes: SRP 的实测结果非常亮眼。在 4K 提示词、B=1 解码条件下，红线表示传统串行 CLR，深度从 2 翻倍到 4 时单步延迟从 4.485 毫秒飙升到 7.974 毫秒，涨幅 78%。蓝线表示合并核心调用的 SRP，同样翻倍深度，延迟仅从 2.781 毫秒微增至 2.808 毫秒，增幅不到 1%，在 k*=4 时拿到 2.84 倍加速，同时 NLL 甚至略优于串行基线的 1.3465。 -->

# Limits: 100B scale, KV cache, unmatched runs
%% beat: overhead
- **Scale**: `4.8B/0.46B` active, `100B` tok, `1` seed; `k=4` dipped at `10B–20B` tok
- **Serving**: SRP cuts ==latency== at `B=1`, not FLOPs or per-loop KV caches
- **Caveats**: `CLR-loop4` ran `67.73B` tok; 2-factor PLT ablation; GPU omitted; **no code**
> Not shown: `>10B` active pretraining, high-batch SRP, or multi-seed variance
<!-- notes: 落地前需要看清五个边界。第一，实验规模限于 0.46B 激活与 100B token，且单种子；k=4 在训练早期 10B 到 20B token 时曾出现轻微变差。第二，SRP 节省的是 B=1 时的串行延迟，总计算量和每轮独立 KV 缓存并没有减少，大 batch 下是否划算尚未验证。第三，ASD 对比中 CLR-loop4 少看了约三分之一 token，PLT 消融同时改了两个变量，且论文未说明具体 GPU 型号和开源计划。 -->

# Summary
%% beat: summary
- Serial deep loops spike latency (`4.485 → 7.974 ms`, **+78%**)
- ==Dual-use CLR==: ❶ bypass, ❷ `(28,16,12,8)` batches, ❸ ASD (`+0.70%`), ❹ SRP parallel core
- NLL **1.3508** vs `1.4038`; ASD **4.41x** (`69.3 tok/s`); SRP **2.84x** (`2.808 ms`)
- `arxiv.org/abs/2612.35519` · Baidu Research · Questions?
%% qr: https://arxiv.org/abs/2612.35519
