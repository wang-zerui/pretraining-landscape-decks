---
title: "Dory2.0 4B: A Looped Language Model That Teaches Itself"
authors: "Faisal Ladhak*, Shantanu Acharya*, Adi Renduchintala, Brian Chmiel, et al."
affiliations: "NVIDIA Nemotron Labs · Open weights (BF16 / NVFP4 / GGUF)"
venue: "Lab Research Blog (Dec 22, 2026) · Pretraining Research Survey"
url: "research.nvidia.com/labs/nemotron/dory2.0/"
theme: light
font: Liberation Sans
accent: "#1F4E79"
problem: "#C00000"
good: "#2E7D32"
page_numbers: true
minutes: 15
---

<!-- story:
plot: P2 unnoticed fact (+ P4 old dream, new substrate: looped LM on GDP-hybrid)
mcguffin: "elastic depth distillation"
villain: depth-blind looping on KV-heavy attention layers with siloed loop depths
bar: match 26B-35B-class reasoning inside a 4B dense footprint up to 256K context with elastic k in {1,2,3,4}
pain: 19.6-point average gap between k=1 (38.5) and k=4 after RL (before Depth Distillation), plus 2.5x attention KV cache at k=4
suitors: naive attn-heavy looping (dies: 2.5x KV at k=4, 15 vs 6 attn slots), blind unconditioned hand-off (dies: no progress i/k or budget k/K signal), mixed-depth + RL only (dies: 19.6-pt k=1 gap, extra loop FLOPs from token 0)
dark: pushing depth to k=4 breaks attention KV memory, while keeping k=1 leaves a 19.6-point deficit (and larger weights break the 4B fit)
turn: 46 of 52 layers are GDP+MLP (only 3 of 6 full-attention layers repeat inside R); higher k teaches lower k on-policy with no verifier; looping cuts output tokens 34% (k=2) to 44% (k=4)
tags: ❶ Hybrid GDP-Attention & adaptive-delta loop  ❷ Delayed mixed depth & 10% override  ❸ On-policy Depth Distillation  ❹ Last-loop KV & self-speculative serving
release: k=1 avg 38.5 -> 43.3 (+12.5%), gap 19.6 -> 15.3 pts; k=4 avg 58.6 beating Qwen3.6-35B-A3B (58.4 derived); 1.78x self-spec decode at B=1 (8K)
url: https://research.nvidia.com/labs/nemotron/dory2.0/
-->

# One 4B checkpoint scales depth from 52 to 124 layers
%% beat: hook
![Single 4B checkpoint scales effective depth from 52 to 124 layers](figures/dory_00_hook.png){right 55%}
- Dense 4B hybrid built at NVIDIA Nemotron Labs
- Loops shared 24-layer block `k in {1,2,3,4}` times
- Open BF16 / NVFP4 / GGUF weights up to 256K ctx
<!-- notes: Dory2.0 是 NVIDIA Nemotron Labs 在 2026 年 12 月 22 日发布的 4B 密集混合循环语言模型。右侧示意图展示了它的核心卖点：同一个 4B 权重检查点在推理时可以按请求设置循环次数 k（1 到 4），输入块 I 与输出块 O 各跑一次，中间 24 层共享循环块 R 重复执行 k 次，有效深度从 52 层弹性扩展到 124 层，并支持 256K 长上下文。 -->

# RL leaves a 19.6-point gap across loop depths
%% beat: stakes
%% big: 19.6 pts
%% sub: 13-benchmark average deficit of k=1 (38.5) vs k=4 after RL, before Depth Distillation
%% source: NVIDIA Nemotron Labs Dory2.0 blog (Dec 22, 2026); default per-loop KV also grows 2.5x at k=4
<!-- notes: 弹性深度听起来很美，但在进入正题前必须先看清代价：在完成预训练、SFT 和 200 步异步 GRPO 强化学习之后，Dory2.0 在 k=1 时的 13 项基准平均分只有 38.5，比 k=4 足足落后了 19.6 分；与此同时，如果每一轮循环都单独保留全注意力 KV 缓存，k=4 时的注意力 KV 显存还会膨胀到 k=1 的 2.5 倍。 -->

# Running example: input I, shared R, and output O
%% beat: background
![Running example: Dory2.0 4B blocks I(14), shared R(24), O(14)](figures/dory_01_bg_toy.png){full}
<!-- notes: 这是全篇沿用的运行示例。一个输入 token x_t 先经过 14 层输入块 I，注意这里不加任何循环条件，产出的中间表示 h_in 和输入块 KV 缓存对所有 k 完全一致。接着进入虚线框内的 24 层共享循环块 R，它以参数 theta 重复执行 k 轮并维护隐藏状态 s_i。最后 s_k 交给 14 层输出块 O 和 LM Head 得到 logits，总有效深度为 28+24k。 -->

# Only three of six attention layers sit inside R
%% beat: background
![Layer breakdown: 23 GDP, 6 full attention, 23 MLP across I, R, O](figures/dory_02_bg_layers.png){full}
<!-- notes: 把 52 个物理层拆开看，包含 23 层 Gated DeltaProduct（GDP）线性注意力、6 层无位置编码的分组全注意力，以及 23 层平方 ReLU MLP。最关键的结构事实是：这 6 层全注意力中有 3 层位于静态的 I 和 O 中（官方未细拆 I/O 各占几层），只有 3 层放在重复执行的 R 里。其余被反复计算的几乎都是固定状态大小的 GDP 和 MLP 层。 -->

# Naive per-loop attention KV swells memory to 2.5x
%% beat: suitor
![Suitor 1: per-loop KV slots grow from 6 to 15 at k=4](figures/dory_03_suitor_kv.png){right 55%}
- Static I/O keeps 3 full-attention KV caches
- Recurrent 3 attention layers store 1 slot per loop
- !!15 total attention slots!! at `k=4` vs 6 at `k=1`
<!-- notes: 第一个朴素做法是在 Dory1.0 的滑动窗口加全注意力混合架构上直接为每轮循环开辟独立 KV 缓存。图右侧可以看到，静态块本身占 3 槽，循环块里的 3 层注意力在 k=1 时占 3 槽，到了 k=4 就变成 12 槽，总计 15 个随上下文长度线性增长的 KV 槽位，即 2.5 倍注意力 KV 开销，在 256K 长文本下极其昂贵。 -->

# Blind loop hand-offs blur pass progress and budget
%% beat: suitor
![Suitor 2: unconditioned loop hand-off lacks i/k and k/K](figures/dory_04_suitor_pass.png){right 55%}
- Same shared weights run every pass `i=1..k`
- No signal separates mid-loop from exit pass
- !!Raw state overwrite!! perturbs already-settled tokens
<!-- notes: 第二个问题是无条件的直接循环传递。同一组共享权重在第一轮、中间轮和最后一轮反复执行，却既不知道当前进度 i/k，也不知道总预算 k/K。一个已经算稳的简单 token 也会在后续循环中被强行覆盖隐藏状态，模型无法按 token 难度决定是停在原地还是继续深推。 -->

# Mixed-depth from token 0 wastes FLOPs and starves k=1
%% beat: suitor
![Suitor 3: mixed-depth from 0T and RLVR without teacher](figures/dory_05_suitor_train.png){right 55%}
- Training `k in {1..4}` from 0T adds early loop cost
- RLVR alone gives sparse sequence-level reward only
- !!k=1 trails k=4 by 19.6 pts!! without distillation
<!-- notes: 第三个朴素方案是从第一个 token 开始就均匀混训 k=1 到 4，并且只靠 RLVR 强化学习拉齐不同深度。图中上半部分显示，早期表征尚未成型时就反复循环纯属浪费算力；下半部分显示，即使经过 RL，浅层工人 k=1 只能从自身采样出的短轨迹中获得稀疏标量奖励，无法直接吸收深层 k=4 学到的多步推理信息。 -->

# Villain: depth-blind looping on KV-heavy layers
%% beat: villain
![Structural villain: KV-heavy recurrence, blind seams, siloed depths](figures/dory_06_villain.png){full}
> Neither looping nor 4B size is broken: ==blind, siloed recurrence== drives the waste
<!-- notes: 把三个失败案例并排看，真正的结构性反派浮出水面。不是循环本身不好，而是三个耦合缺陷：第一，如果在循环块里堆叠重 KV 的注意力层，每多一轮都复制显存；第二，循环边界缺乏进度与预算条件及自适应门控；第三，训练后 k=1 与 k=4 各自为战，深层推理能力不会自动回流到浅层。 -->

# Deepening loops breaks KV budgets; k=1 loses quality
%% beat: dark
![Dark moment: two-horned dilemma between k=4 KV bloat and weak k=1](figures/dory_07_dark.png){full}
<!-- notes: 这形成了一个两难死局。左侧面板 a：把循环拉到 k=4 能获得强推理能力，但默认每轮独立 KV 缓存会撞上长上下文显存墙；右侧面板 b：想省开销退回 k=1，分数又骤降近 20 分，而如果干脆把参数扩到 26B 或 35B，又彻底违反了 4B 密集部署的内存预算。有没有不用增大参数量就能同时破局的抓手？ -->

# Measured fact: looping cuts output tokens 34% to 44%
%% beat: observation
![Geomean output token reduction: -34% at k=2, -44% at k=4](figures/dory_chart_tokens.png){right 55%}
- Geomean output length over 13 benchmarks vs `k=1`
- `k=2` cuts tokens **-34%**; `k=4` cuts **-44%**
- Shorter chains + higher pass rates offset loop compute
<!-- notes: 论文给出了一条反直觉的实测事实：多循环虽然增加了每个 token 的计算量，却大幅减少了模型解答问题所需的总输出 token 数。如图所示，在 13 项基准的几何平均上，k=2 的输出长度比 k=1 少了 34%，k=4 少了 44%，而且绝大部分节省都在第二轮循环就已经兑现，这为用深度换长度提供了经济基础。 -->

# Insight: hybrid GDP loops teach shallower depths on-policy
%% beat: insight
![Before: heavy siloed loops vs Dory2.0: GDP-hybrid + self-teaching](figures/dory_08_insight.png){full}
> ==Elastic depth distillation== pairs O(1)-state GDP loops with higher-k self-teaching
<!-- notes: 基于两个关键事实——循环块中 46/52 层是固定状态的 GDP 与 MLP，以及循环能砍掉 34% 到 44% 的输出长度——Dory2.0 提出弹性深度蒸馏范式。左侧是旧的沉重且孤立的循环；右侧是新方案：用 GDP 替代滑动窗口、用带条件的自适应 delta 接缝控制每一轮更新幅度，再让高 k 自己在策略内给低 k 打分教学。 -->

# Four challenges to realize elastic depth distillation
%% beat: challenges
- ❶ Distinguish loop passes → ==Conditioned Adaptive-Delta==
- ❷ Mix depth safely → ==Delayed Mixed + 10% Override==
- ❸ Transfer `k=4` to `k=1` → ==Depth Distillation (OPD)==
- ❹ Avoid 2.5x KV & extra drafter → ==Last-Loop KV & Self-Spec==

# End-to-end Dory2.0 pipeline spans pretrain to serving
%% beat: overview
![Dory2.0 overview: 4 tagged stages from architecture to elastic serving](figures/dory_09_overview.png){full}
<!-- notes: 这张总览图把四个挑战一一串起来。挑战一在结构层面构建带自适应 delta 门和条件向量 c_i 的 GDP 混合循环；挑战二在 7T 预训练中前半程跑 k=1、后半程零初始化切入混合深度并保留 10% 的 DP rank 专跑 k=1；挑战三在 SFT 与 RL 之后执行同权重深度蒸馏；挑战四在推理侧提供末轮 KV 覆盖与自投机解码。 -->

# ❶ Shared R cannot tell exit pass from mid-loop pass
%% beat: quest
![Quest 1 problem: Req A (k=2 exit) and Req B (k=4 mid) collide in R](figures/dory_10_q1_prob.png){full}
<!-- notes: 先看挑战一在运行示例上的冲突。左侧有两个同时到达的请求：请求 A 总共只要 k=2，现在第 2 轮就是收尾准备送入 O；请求 B 总预算 k=4，第 2 轮才走了一半。没有外部信号时，它们撞进同一组参数 theta 的盲循环块 R，模型既不知道该收敛还是继续发散，也无法放过已经算好的 token。 -->

# ❶ Adaptive-delta gates move only tokens needing work
%% beat: mechanism
![Quest 1 step 1: state entry s_tilde_i](figures/dory_11_q1_mech_s1.png){full}
--
![Quest 1 step 2: loop conditioning c_i added](figures/dory_11_q1_mech_s2.png){full}
--
![Quest 1 step 3: adaptive-delta update gate](figures/dory_11_q1_mech_s3.png){full}
<!-- notes: 来看三步机制构建。第一步，每轮入口接收前一轮状态加原始输入 h_in；第二步，加入由正弦嵌入 MLP 生成的 256 维条件向量 c_i，编码当前进度 i/k 与预算 k/K，通过 AdaLN、门控低秩修正和输出门注入 R 和 O（输入块 I 保持无条件），且切换时零初始化；第三步，出口用逐 token 逐通道的自适应 delta 门 beta_hat 乘以退出门，让已收敛的 token 小步跳过，需要深想的 token 大步更新，并且推理时只需预计算 10 组 (i,k) 参数。 -->

# ❷ Per-layer FSDP deadlocks when ranks draw different k
%% beat: quest
![Quest 2 problem: DP Rank 0 (k=4) and Rank 1 (k=1) mismatch collectives](figures/dory_12_q2_prob.png){full}
<!-- notes: 再看挑战二在分布式预训练时的工程雷区。在数据并行训练中，如果 Rank 0 抽到 k=4 要把循环块 R 跑四遍，而 Rank 1 抽到 k=1 只跑一遍，一旦按单层粒度切分 FSDP 单元，第二轮的 all-gather 通信就会在 Rank 1 上永久失配死锁。同时，如果没有固定比例强制练 k=1，单轮精度也会被混合批次拖垮。 -->

# ❷ Delayed mixed depth cuts loop cost to 1.31x
%% beat: mechanism
![Quest 2 step 1: phase 1 k=1 pretraining](figures/dory_13_q2_mech_s1.png){full}
--
![Quest 2 step 2: zero-init switch to uniform mixed depth](figures/dory_13_q2_mech_s2.png){full}
--
![Quest 2 step 3: 10% override and root-owned FSDP2 R](figures/dory_13_q2_mech_s3.png){full}
<!-- notes: Dory2.0 用三步解决训练代价与通信一致性的问题。第一步，前 3.5T token（8K 序列）完全以 k=1 预训练，不花任何循环开销；第二步，在 3.5T 处以零初始化接入条件向量 c_i，平滑切换到均匀采样 k∈{1,2,3,4} 的后 3.5T 阶段及 50B 的 256K 长文本扩展，总层执行成本仅约 1.31 倍；第三步，每微批轮换 10% 的 DP rank 强制跑 k=1 保底，并在 NeMo AutoModel 的 FSDP2 中把第 14–37 层 R 整体钉死在 root FSDP 单元，彻底杜绝跨 rank 集合通信失配。 -->

# ❸ RLVR alone leaves k=1 19.6 points behind k=4
%% beat: quest
![Quest 3 problem: GRPO workers run fixed k with sparse scalar rewards](figures/dory_14_q3_prob.png){full}
<!-- notes: 第三个挑战发生在后训练阶段。在 4 个 epoch 的 256K 打包 SFT 后，Dory2.0 在 NeMo RL / NeMo Gym 的 23 个环境上跑了 200 步异步 GRPO，按 4:1:1:1 比例分配 k=1..4 的 prompt（α=0.3 偏向难样本给大 k）。问题在于每个 rollout worker 固定一种 k，并且只有序列末尾的稀疏二元奖励，导致浅层 k=1 根本学不到深层 k=4 在中间 token 上的思考轨迹。 -->

# ❸ High-k teaches low-k on-policy with no verifier
%% beat: mechanism
![Quest 3 step 1: student rollout on math+code prompts](figures/dory_15_q3_mech_s1.png){full}
--
![Quest 3 step 2: same weights at higher k score every token](figures/dory_15_q3_mech_s2.png){full}
--
![Quest 3 step 3: dense signal updates shared theta](figures/dory_15_q3_mech_s3.png){full}
<!-- notes: 这就是本文最亮眼的深度蒸馏（Depth Distillation），本质是一种免验证器、免奖励模型的在策略蒸馏（OPD）。第一步，只用数学和代码 prompt，让低循环数的学生自己采样输出完整序列 y_1..T；第二步，切换到同一个检查点 theta 的更高循环数 k 作为老师，逐个 token 对学生回答打分；第三步，把老师偏好更高的 token 概率差变成密集梯度回传给共享权重 theta，连从未当过学生的 k=4 也因此受益。 -->

# ❹ Elastic k=4 serving bloats KV and needs a drafter
%% beat: quest
![Quest 4 problem: 15 attn KV slots and separate draft model weights](figures/dory_16a_q4_prob.png){full}
<!-- notes: 第四个挑战聚焦于推理部署。右侧看到传统投机解码需要额外挂载一个小草稿模型并维护第二份 KV 缓存，破坏了单检查点的简洁性；左侧看到如果按每轮循环保留全注意力 KV，k=4 时要存 15 个槽位，长上下文显存压力骤增。下面看如何零重训同时化解这两个负担。 -->

# ❹ Last-loop KV and self-spec decode need no extra weights
%% beat: mechanism
![Quest 4 step 1: default 15 attn KV slots](figures/dory_16_q4_mech_s1.png){full}
--
![Quest 4 step 2: last-loop KV overwrite keeps 1x attn KV](figures/dory_16_q4_mech_s2.png){full}
--
![Quest 4 step 3: self-speculative decode shares I-block KV](figures/dory_16_q4_mech_s3.png){full}
<!-- notes: 第四个挑战落到推理服务上，包含两项零重训技巧。左半边是末轮 KV 缓存（Last-Loop KV）：默认每轮循环占 3 槽，k=4 共 15 槽；打开该选项后，解码每个 token 时后续循环直接覆盖前一轮写的 K/V，使注意力 KV 永远维持在 k=1 的 1 倍大小，GDP 则保留固定大小的每轮状态。右半边是自投机解码：因为输入块 I 无条件且所有 k 共享完全相同的 I-KV，同一份权重用 k=1 连草拟 4 个 token，再用 k=4 一次并行验证并做拒绝采样，分布严格无损且无需独立草稿模型。 -->

# Putting it together: one 4B model end to end
%% beat: together
![Putting it together: 7T pretrain, SFT+RLVR, DD, elastic 4B deploy](figures/dory_17_together.png){full}
<!-- notes: 把四个模块连起来看完整生命周期：3.5T 的 k=1 预训练打地基，3.5T 混合深度加 50B 长文本扩展赋予弹性深度，4 轮 256K 打包 SFT 与 200 步异步 GRPO 激发推理，数学加代码上的深度蒸馏把 k=4 的能力反哺回 k=1，最后以 BF16、NVFP4 和 GGUF 开放权重配合末轮 KV 与自投机解码部署。底部标出了工程栈状态：NeMo AutoModel 已支持，vLLM 和 llama.cpp 的 PR 仍处于未合并状态。 -->

# Evaluation setup, scope, and four questions
%% beat: eval
- **13 benchmarks** via NeMo Gym / Evaluator SDK (`(Elo-500)/20` for GDPval)
- **Caveats**: single run per setting, English-only, MoE baselines have ~3-4B active
- **Q1** Accuracy at `k=1..4` vs 4B–35B?  **Q2** DD lift?  **Q3** Cost/task?  **Q4** Serving?
<!-- notes: 评测使用 NVIDIA 内部的 NeMo Gym 与 NeMo Evaluator SDK，覆盖数学、代码、智能体、长文本和指令遵循共 13 项基准。这里必须先交代三个重要边界：第一，每个设置都是单次运行，存在小幅波动（例如 τ³-Banking 在 k=3 为 20.0 而 k=4 为 19.7）；第二，仅支持英文；第三，对比的 Gemma4-26B-A4B 和 Qwen3.6-35B-A3B 是 MoE，活跃参数只有 3–4B，所以 Dory2.0 赢在总参数存储而非更低单 token 算力。 -->

# Dory2.0 k=4 hits 58.6 avg, topping 35B-A3B MoEs
%% beat: result
![13-benchmark average and key tasks across k=1..4 vs baselines](figures/dory_chart_bench.png){full}
> At `k=4`, **4B** dense beats `Qwen3.6-35B-A3B` (`58.4` derived); `k=1` (`43.3`) trails `Qwen3.5-4B` (`45.0`)
<!-- notes: 回答 Q1。左图是 13 项基准平均分（基线均值按博客官方 (Elo-500)/20 公式派生计算）：Dory2.0 从 k=1 的 43.3 一路跳升到 k=2 的 55.0、k=3 的 57.8 和 k=4 的 58.6，其中第二轮贡献了最大涨幅；k=4 反超了总参 35B 的 Qwen3.6-35B-A3B（58.4）。右图展示单项优势：三项数学基准、τ³-Banking 和长文本 AA-LCR 均拿第一，但在 SWE-bench Verified（65.5 vs 69.9）等任务上仍略逊于 35B-A3B。 -->

# Depth distillation lifts k=1 from 38.5 to 43.3 (+12.5%)
%% beat: result
![Depth distillation before vs after and relative change bounds](figures/dory_chart_dd.png){full}
> Gap narrows **19.6 -> 15.3 pts**; `k=4` gains `+0.9%` despite never acting as student
<!-- notes: 回答 Q2，直接兑现第 2 页的 19.6 分痛点。左图可见，仅在数学与代码 prompt 上做深度蒸馏，k=1 平均分就从 38.5 涨到 43.3（+12.5%），与 k=4 的差距从 19.6 缩窄到 15.3，且共享权重让从未当过学生的 k=4 也涨了 0.9%。右图同时诚实列出边界：AIME/IMO/TB2.1/HLE 在 k=1 飙升 21%–31%，SWE-bench 涨 15%，但 IFBench 在每个 k 都下跌 0.9%–3.6%，GDPval 在 k=4 下跌，τ³-Banking 在 k=1 和 k=4 下跌。 -->

# Two loops win cost/task on 10/13; self-spec hits 1.78x
%% beat: result
![Self-speculative decode speedup and cost per solved task win counts](figures/dory_chart_cost_spec.png){full}
> Last-loop KV keeps **1x** attn KV at `~1.4 pt` avg drop (10 benches); output length changes `<=4%` on 8/10
<!-- notes: 回答 Q3 和 Q4。左图是自投机解码吞吐加速（相对无投机 k=4）：在 batch=1 时，1K prompt 达 1.73 倍、8K prompt 达 1.78 倍；但随 batch 增大计算饱和，batch=64 时收窄到 1.29 倍与 1.45 倍。右图是计入所有失败尝试后的单题解题成本对比：k=2 在 13 项基准中有 10 项比 k=1 更便宜（SciCode/GDPval/TB2.1 不足一半），k=4 占 6 项，说明 k=2 才是默认甜点。另外，末轮 KV 在 10 项基准上仅损失约 1.4 分平均分。 -->

# Summary: 4B self-teaching loop beats 35B MoE footprint
%% beat: summary
%% qr: https://research.nvidia.com/labs/nemotron/dory2.0/
- **Result**: gap `19.6->15.3`; `k=4` **58.6** avg
- ❶ **GDP loop**: 23 GDP / 6 Attn / 23 MLP
- ❷ **Delayed mix**: `1.31x` cost; `10%` override
- ❸ **Depth Distill**: `k=1` `+12.5%` (IFBench drops)
- ❹ **Serve**: `1x` KV, `1.78x` self-spec
- **Limits**: 1-run, EN-only, unmerged PRs
<!-- notes: 总结全篇。Dory2.0 证明在 4B 密集权重里，靠 GDP 混合循环、延迟混训、在策略深度蒸馏和零重训服务技巧，可以用弹性深度击败更大总参的 MoE 基线。同时请务必注意研究边界：没有单独消融 GDP 对比 SWA 或自适应 delta 对比 Dory1.0，评测为英文单次运行，且 vLLM 与 llama.cpp 的支持 PR 尚未合并，扫描右下角二维码可访问官方博客与开放权重。 -->
