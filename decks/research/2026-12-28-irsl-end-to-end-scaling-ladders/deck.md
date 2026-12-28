---
title: "IRSL-Ladder: End-to-End Scaling Ladders via Item-Response Scaling Laws"
authors: "Cole Hawkins, Tijmen Blankevoort"
affiliations: "NVIDIA (arXiv:2612.36051v1, Dec 22, 2026)"
venue: "Pretraining Architecture & Infra Research Landscape (2026)"
url: "arxiv.org/abs/2612.36051"
theme: light
font: FreeSans
accent: "#1F4E79"
problem: "#C00000"
good: "#2E7D32"
page_numbers: true
minutes: 12
---

<!-- story:
plot: P1 broken abstraction / P2 unnoticed measurement flaw (uncalibrated BpB and raw accuracy break scaling across PT, SFT, and RL)
mcguffin: "Item-Response Scaling Law (shared latent capability axis theta)"
villain: uncalibrated measurement layer combining blind base-BpB proxies, floor-clipped raw pass/fail scores, and unaudited eval items
bar: predict held-out post-trained benchmark scores and compare RL recipes across 470M-8B on a 320x compute ladder
pain: equal LM loss variants differed by up to 10% on agentic coding (Mistral Large 4 [9]); best BpB link suffers 6.7-6.8 pts held-out MAE
suitors: base/instruct BpB link (dies: blind to SFT/RL changes, 6.7-19.7 pts MAE), raw thresholded pass/fail (dies: floor-clipped to 0 at small rungs across hard items), unaudited 16-bench pool (dies: 813 inverted/broken items + MMLU-Redux inflates LOO MAE by +0.021)
dark: tracking BpB alone misses SFT/RL entirely, while tracking raw pass/fail breaks log-linear fits at small rungs
turn: fitting 2PL/multi-dim IRT across 33 models and 15 audited benches drops held-out MAE to 2.7 pts (15/0) and 3.9 pts (15/11), 1.7-2.5x lower than BpB
tags: ❶ Shared latent theta + anchors  ❷ Item & LOO benchmark audit  ❸ RL as horizontal compute shift
release: 1.7-2.5x lower held-out MAE vs BpB; 4 latent capabilities cut MAE 4.40 -> 3.51 (-0.89 pts); projects 8B to Qwen3.5-27B parity at 929 TPP (4.7e23 FLOPs)
url: https://arxiv.org/abs/2612.36051
-->

# LLM ladders span pretraining, SFT, and RL
%% beat: hook
![End-to-end ladder pipeline from pretraining 470M-8B through SFT and GRPO RL to downstream capabilities](figures/d1_01_hook_pipeline.png){right 55%}
- Pretraining loss rarely predicts final post-trained skill
- SFT adds `+20%` tokens at `128K` context
- GRPO RL reshapes math, code, and IF scores

# Equal LM loss hides 10% accuracy gaps
%% beat: stakes
%% big: 10%
%% sub: agentic coding gap between equal-LM-loss variants (Mistral Large 4 [9]); BpB link hits 6.7-6.8 pts MAE
%% source: Hawkins & Blankevoort, arXiv:2612.36051v1 (§1, Table 4)

# A 16-model hybrid ladder spans 470M to 8B
%% beat: background
![16-model scaling ladder matrix across 5 sizes and 40-640 TPP plus 4 running example items G1, M1, C1, X1](figures/d1_02_bg_ladder.png){full}
> 3:1 Gated Delta Product + global attention, 262k tied vocab, `320x` compute range
<!-- notes: 这是本文构建的端到端缩放阶梯与四个贯穿全篇的示例题。左侧矩阵展示了五个参数规模（470M 到 8B）以及从 @40 到 @640 TPP 的 16 个模型，每个格点都完整跑完预训练和 SFT。其中 1.2B@40 和 2.1B@40 被固定为能力坐标轴的锚点 0 和 1。右侧列出了四个具体测试题：简单题 G1（GSM8K）、中等题 M1（MATH-500）、难题 C1（PolyMath），以及存在瑕疵或评分问题的异常题 X1（MMLU-Redux）。 -->

# Base BpB proxies ignore SFT and RL changes
%% beat: suitor
![Base, SFT, and SFT+GRPO checkpoints all map to the same base BpB proxy](figures/d1_03_suitor_bpb.png){right 55%}
- Base, SFT, and GRPO share one base checkpoint
- `sigmoid(-BpB)` outputs !!one identical score!!
- Instruct BpB collapses on public models (`15.8–26.5` MAE)
<!-- notes: 第一个常见替代方案是两阶段 BpB 代理法，先预测预训练损失，再用 sigmoid 链接函数映射到基准得分。从左向右看，4.0B 的基座、SFT 模型以及 SFT 加 GRPO 模型，由于共用同一个预训练基座检查点，映射后得到完全相同的 Base BpB，导致代理指标对后训练完全失明。如果强行改用 Instruct BpB 去拟合外部模型，误差更是急剧放大。 -->

# Raw accuracy clips small rungs flat at zero
%% beat: suitor
![Raw accuracy curves for G1, M1, and C1 showing zero-slope floor clipping at small scales](figures/d1_04_suitor_rawacc.png){right 55%}
- Hard item `C1` sits flat at `0.0` through `4.0B`
- Easy item `G1` saturates near `1.0` at large scale
- Nonlinear floor leaves !!no slope to extrapolate!!
<!-- notes: 第二个常见做法是直接拿原始通过率 pass@1 做拟合。沿着横轴从 470M 走到 8B，简单题 G1 早早升到高位趋于饱和，而难题 C1 在 470M 到 4.0B 之间几乎贴着零轴，形成图底部斜线标出的零斜率死区。因为题目难度没有与模型能力解耦，小模型在难题上没有梯度信号，强行外推会严重失真。 -->

# Uncalibrated measurement breaks cross-stage scaling
%% beat: villain
![Three faces of the measurement villain: proxy gap, thresholded scores, and unaudited eval items](figures/d1_05_villain.png){full}
> Reliable laws require calibrating the ==measurement layer== before fitting slopes
<!-- notes: 综合来看，真正的反派不是缩放律公式本身，而是未经校准的评测度量层。图中三个红框揭示了它的三个切面：第一，语料级 BpB 代理不等于具体题目正确率，对 SFT 和 RL 失明；第二，二值化截断得分把小模型钉在零点，无法跨难度拼接曲线；第三，题库中混入未审计的异常题 X1，模型越强反而越容易丢分。 -->

# Both BpB and raw scores leave critical blind spots
%% beat: dark
![Two-horned dilemma: BpB cannot rank SFT or RL while raw pass/fail clips small rungs at zero](figures/d1_06_dark_dilemma.png){full}
<!-- notes: 这让研发团队陷入了两难困境。看左侧分支 a，如果只追踪预训练 BpB，虽然 470M 到 8B 的曲线非常光滑，但它对同一个基座衍生出的不同 SFT 或 RL 配方毫无分辨能力。看右侧分支 b，如果直接追踪后训练原始得分，虽然测的是最终模型，但在难题 C1 上小模型全面归零，既非线性又无法可靠外推。 -->

# Tied embeddings dominate 57% of the 470M model
%% beat: observation
![Bar chart showing tied embedding share: 470M 57%, 1.2B 34%, 2.1B 25%, 4.0B 17%, 8B 10%](figures/d1_chart_emb_share.png){right 60%}
- Large `262K` vocab skews small-model parameter counts
- `470M` devotes `57%` of `N` to tied embeddings
- Authors exclude `470M` from the `(N, D)` slope fit
<!-- notes: 在正式建模之前，论文发现了一个容易被忽视的结构事实。因为词表高达 262K 且采用绑定词嵌入，470M 梯级模型中有整整 57% 的参数其实是词嵌入表，而到了 8B 规模这一比例降到 10%。如果把 470M 混入总参数量 N 的缩放回归，斜率会被严重扭曲，因此作者在拟合二维缩放律时明确排除了 470M，只使用 1.2B 及以上的 11 个模型。 -->

# Replace BpB links with a shared latent IRT ruler
%% beat: insight
![Before vs After: two-step BpB link replaced by direct Item-Response Ladder mapping PT+SFT+RL to latent theta](figures/d1_07_insight.png){full}
> Pool `15` audited benchmarks on ==one latent capability axis θ==, separating skill from difficulty
<!-- notes: 这催生了本文的核心洞察：跳过中间的 BpB 代理，直接引入心理测量学中的项目反应理论 IRT。左侧旧范式把算力先压成单一语料 BpB 再映射回分数，丢失了后训练和题目难度信息。右侧新范式将 15 个审计后的基准池化到同一条潜在能力轴 θ 上，每道题拥有独立难度 d_i 和区分度 b_i，从而同时拟合预训练、SFT 和 RL。 -->

# Three challenges for capability scaling laws
%% beat: challenges
- ❶ Link easy and hard items linearly → ==2PL IRT + Anchors==
- ❷ Keep broken items from skewing slopes → ==Item & LOO Audit==
- ❸ Place RL compute on the SFT ruler → ==Compute Multiplier==

# IRSL-Ladder audits items, fits IRT, and shifts RL
%% beat: overview
![System overview: 33 models and 16 benches flow through 2 Item and Bench Audit, 1 IRT Scaling Fit, and 3 RL Ladder Eval](figures/d1_08_overview.png){full}
<!-- notes: 这是 IRSL-Ladder 的完整流程。最左侧输入 16 个自研阶梯模型和 17 个开源指令模型，共 33 个模型在 16 个基准、13,036 道题上的作答矩阵。阶段 2 先执行题目级和基准级双重审计，剔除 X1 异常题与 MMLU-Redux。阶段 1 在干净题库上拟合二维和四维 IRT 并得到对数线性缩放律。阶段 3 将 GRPO 后训练测作相对 SFT 线的算力偏移。 -->

# ❶ 2PL IRT bridges easy G1 and hard C1 items
%% beat: mechanism
![IRT step 1: model points placed along shared latent axis theta with 1.2B@40 anchored at 0 and 2.1B@40 at 1](figures/d1_09_q1_mech_s1.png){full}
--
![IRT step 2: logistic item curves for G1, M1, and C1 bridge small and large model scales](figures/d1_09_q1_mech_s2.png){full}
--
![IRT step 3: log-linear law theta = -0.44 + 0.80 n + 0.48 t fits 11 models >= 1.2B](figures/d1_09_q1_mech_s3.png){full}
> `E[y_mi] = σ(b_i(θ_m − d_i))`; `@40` line achieves LOO `R² = 0.98` (in-sample `0.99`)
<!-- notes: 逐步看机制一如何打通不同难度。第一步在共享潜在轴 θ 上摆放各梯级模型，并将 1.2B@40 锚定在 0、2.1B@40 锚定在 1 以消除尺度和位移自由度。第二步画出 G1、M1、C1 三条逻辑斯蒂曲线，简单题 G1 在小模型区间提供斜率，难题 C1 在大模型区间接力提供斜率。第三步在 1.2B 及以上 11 个模型上得到对数线性公式 θ = -0.44 + 0.80n + 0.48t。 -->

# ❷ Stronger models fail broken item X1
%% beat: quest
![Comparison of normal item curve with positive slope vs broken inverted item X1 whose pass rate drops as theta rises](figures/d1_10_q2_problem.png){full}
<!-- notes: 再看机制二要解决的数据噪声问题。左图是正常题目 G1 或 M1，随着模型潜在能力 θ 提高，正确率单调上升，区分度斜率 b_i 大于零。右图是异常题 X1，可能因为题面歧义、标准答案错误或判分脚本缺陷，能力越强的模型反而更容易掉入陷阱导致通过率下跌。这类题目若不剔除，会直接拉偏整条缩放曲线的斜率。 -->

# ❷ Audits drop 813 items and MMLU-Redux
%% beat: mechanism
![Audit step 1: raw pool of 16 benches and 13,036 items including G1, M1, X1, and MMLU-Redux](figures/d1_11_q2_mech_s1.png){full}
--
![Audit step 2: Stage A flags declining pass rates and removes 813 items (6.2%)](figures/d1_11_q2_mech_s2.png){full}
--
![Audit step 3: Stage B runs LOO bench audit, drops MMLU-Redux, and keeps 15 clean benches](figures/d1_11_q2_mech_s3.png){full}
> Derived clean pool: `13,036 − 813 − (1,000 − 21) = 11,244` retained items
<!-- notes: 逐步看双重审计流水线。第一步是包含 16 个基准、13,036 道原始题目的题池，混有 G1、M1、异常题 X1 以及 1,000 道 MMLU-Redux。第二步阶段 A 检查每道题随模型变强的通过率变化，标出并剔除 813 道倒挂或判分异常题，占总池 6.2%。第三步阶段 B 做留一法基准检验，发现移除 MMLU-Redux 使误差下降最多，最终保留 15 个干净基准。 -->

# ❸ GRPO gains map to compute multipliers
%% beat: mechanism
![RL step 1: SFT scaling line in log2 compute vs theta](figures/d1_12_q3_mech_s1.png){full}
--
![RL step 2: GRPO points lift vertically above SFT line, translating to a horizontal compute multiplier except 8B early stop](figures/d1_12_q3_mech_s2.png){full}
> 8 rollouts/prompt yield `1.84x` compute multiplier over SFT (uninformative GRPO groups excluded)
<!-- notes: 看机制三如何统一后训练度量。第一步先画出 SFT 阶段在 log2 算力与能力轴 θ 上的直线基线。第二步叠加额外消耗 1% 算力的 GRPO 训练点：每个阶梯模型在 θ 上产生垂直跃升，沿着 SFT 直线向右投影就能读出等效的算力乘子。图中 8 条采样滚出相当于 1.84 倍等效算力，但红点标出的 8B 模型因后期验证下降在 0.78% 算力处提前早停。 -->

# One ruler connects pretraining, SFT, and RL
%% beat: together
![Putting it together: Pretrain+SFT -> Clean Eval Matrix (15 benches) -> IRT Capability Law -> RL HPO and compute budgeting](figures/d1_13_together.png){full}
<!-- notes: 把三个机制拼在一起，就构成了一套端到端决策闭环。左侧 470M 到 8B 梯级统一使用 Muon 加 AdamW 预训练和 Nemotron 3 语料；进入阶段 2 后，33 个模型矩阵经过双重审计变成 15 个干净基准；阶段 1 拟合出一维和多维潜在能力律并校验留出集；最终在阶段 3 中，团队可以直接在同一把尺子上比较 4/8/16 条采样的 RL 超参，并为目标 8B 预算算力。 -->

# Evaluation spans 33 models and 15 benches
%% beat: setup
- **Ladder**: 16 models (`470M–8B`, `40–640 TPP`), `8K` PT / `128K` SFT, Muon + AdamW
- **Public**: 17 instruct models (Qwen3.5/2, Gemma 4, Granite 4.2, SmolLM, Phi-4-mini, Dory1.0-4B)
- **Eval**: `T=1.0`, `p=0.95`, `16K` cap; **Q1** IRT vs BpB · **Q2** multi-cap · **Q3** audit & RL
<!-- notes: 评测设置覆盖 16 个内部混合架构阶梯模型和 17 个主流开源指令模型。预训练使用 Nemotron 3 Ultra 配比与 8,192 上下文，SFT 额外增加 20% token 并拉长到 128K。所有评测默认开启思考模式，上限 16,384 token，重点回答三个问题：相对 BpB 能否降低外推误差，多维能力是否更好，以及审计与 RL 预测是否可靠。 -->

# IRT cuts held-out MAE by 1.7–2.5x over BpB
%% beat: result
![Grouped bar chart comparing held-out MAE of IRT vs Bench/Item Base and Instruct BpB on 15/0 and 15/11 splits](figures/d1_chart_bpb_vs_irt.png){right 60%}
- `15/0` (ladder): IRT **2.7 ± 0.5** vs Base BpB `6.7 ± 1.0` (`2.48x` derived)
- `15/11` (+public): IRT **3.9 ± 0.5** vs Base BpB `6.8 ± 1.0` (`1.74x` derived)
- Instruct BpB collapses on public models (`15.8–19.7` pts)
> 64 held-out pairs across GSM8K, MATH-500, MBPP+, HumanEval+ (Table 4)
<!-- notes: 看核心对比结果。在 4 个基准共 64 个留出预测对上，深蓝柱代表只用 15 个梯级模型拟合，斜线浅蓝柱代表加入 11 个公开模型。IRT 将 MAE 压到 2.7 和 3.9 个百分点，而表现最好的 Base BpB 误差高达 6.7 和 6.8，推导比值分别是 2.48 倍和 1.74 倍，与论文报告的 1.7 至 2.5 倍完全一致。若换用 Instruct BpB，加入公开模型后误差飙升到 15.8 甚至 19.7。 -->

# Four capabilities cut error by 0.89 points
%% beat: breakdown
![Dual bar chart of MAE and MRE comparing 1 cap vs 4 human areas vs data-determined K=4](figures/d1_chart_multicap.png){right 60%}
- 1-cap IRT: `4.40 ± 0.59` MAE (`21.7%` MRE)
- 4 human areas: **3.51 ± 0.63** (`−0.89 ± 0.22` paired)
- Data-driven `K=4`: **3.40 ± 0.57** (`+0.12 ± 0.11` vs human)
> 178 held-out pairs with score `≥ 5%` (Table 3); human areas LOO `R² = 0.94–0.98`
<!-- notes: 将单一潜在能力扩展到多维空间后，跨领域预测进一步改善。在得分不低于 5% 的 178 个留出模型-基准对上，一维 IRT 的 MAE 为 4.40，MRE 为 21.7%。拆分成数学、知识、指令遵循和代码四个领域后，MAE 降到 3.51，配对差值改善 0.89 分。自动数据驱动的四维方案达到 3.40，与人工四维基本持平，但在更高维度如 K=6 至 8 时数据驱动更具优势。 -->

# Audit removes 813 items and MMLU-Redux
%% beat: breakdown
![Horizontal bar charts: top dropped item counts by benchmark and leave-one-out delta fit error](figures/d1_chart_audit.png){right 60%}
- Top drops: MGSM (`158`), SuperGPQA (`131`), StructEval-T (`101`)
- Removing **MMLU-Redux** drops LOO MAE `0.146 → 0.125` (**−0.021**)
- `4x` larger effect than next bench (`MMLU-Pro −0.005`)
> Keeping noisy benches distorts the scaling slope across `1.2B–8B`
<!-- notes: 这张双面板展示了双重审计的量化贡献。左图是阶段 A 按基准统计的剔除题数，MGSM、SuperGPQA 和 StructEval-T 居前，全部 16 个基准共剔除 813 题。右图是阶段 B 的留一法敏感度检验，移除红色条 MMLU-Redux 会使全局拟合误差骤降 0.021，是排名第二的 MMLU-Pro 的四倍多；而绿色条 GSM8K 等题库则是锚定缩放律不可或缺的优质数据。 -->

# 8B RL lags forecast; parity costs 4.7e23 FLOPs
%% beat: result
![8B GRPO gain range vs forecast and 8B-to-Qwen3.5-27B training FLOPs forecast with 90% prediction interval](figures/d1_chart_rl_forecast.png){right 60%}
- 8B RL gain: `0.27–0.36` vs `0.43–0.64` forecast (early stop `0.78%`)
- Match Qwen3.5-27B (`15` short benches) at **929 TPP**
- Projected compute: **4.7×10²³ FLOPs** (90% PI: `2.8–8.7×10²³`)
> Uninformative GRPO groups excluded from RL compute accounting
<!-- notes: 最后看前瞻性预测和 RL 实测。左图显示，用 470M 到 4.0B 阶梯外推 8B 在 1% 算力 GRPO 后的预期增益为 0.43 至 0.64，但实际 8B 在 0.78% 算力处出现验证集下滑而早停，仅取得 0.27 至 0.36 增益。右图利用拟合律预测该 8B 架构若要在这 15 个短程基准上追平 Qwen3.5-27B，需要训练到 929 TPP，对应约 4.7e23 FLOPs，90% 置信区间横跨 2.8e23 到 8.7e23。 -->

# Limits: 320x range, single seeds, no agents
%% beat: overhead
- **Span**: `320x` compute ladder (vs `1,000–10,000x` typical PT laws)
- **RL accounting**: uninformative GRPO groups excluded; `8B` stopped at `0.78%`
- **Coverage**: single seed/run; short benches only; **no code released**
> Not shown: `>30B` accuracy, multi-seed variance, or long-horizon agentic tasks
<!-- notes: 客观审视本工作的适用边界。首先是外推跨度只有 320 倍，远小于传统预训练定律的一千至一万倍。其次，RL 算力核算排除了奖励方差为零的无效滚出组，真实集群花费会更高；而且每个梯级和 RL 配置只有单随机种子。最后，15 个基准全是短程任务，不含智能体编程，且作者尚未开源代码。 -->

# Summary
%% beat: summary
- BpB proxies (`6.7–6.8` MAE) and raw pass/fail break cross-stage scaling
- ==IRSL-Ladder==: ❶ latent `θ` (anchors `1.2B/2.1B`), ❷ audit (`−813`, `−MMLU-Redux`), ❸ RL shift
- **1.7–2.5x** lower MAE (`2.7 / 3.9`), 4-cap **3.51**, 27B parity `4.7e23` FLOPs
- `arxiv.org/abs/2612.36051` · NVIDIA · Questions?
%% qr: https://arxiv.org/abs/2612.36051
