---
title: "AutoP: Scaling General Architectures & Optimizers"
subtitle: "Automatic Hyperparameter Parameterization via Maximal Balance"
authors: "Shikai Qiu, Martin Marek, Zixi Chen, Andres Potapczynski, Andrew Gordon Wilson"
affiliations: "New York University · Perplexity AI"
venue: "NeurIPS 2026 · arXiv:2612.46437v1 (29 Dec 2026)"
url: "github.com/shikaiqiu/automatic-parameterization"
theme: light
font: FreeSans
accent: "#1F4E79"
problem: "#C00000"
good: "#2E7D32"
page_numbers: true
minutes: 15
---

<!-- story:
plot: P2 unnoticed fact + P6 missing first-class citizen (every scaling rule is maximal balance on the training program)
mcguffin: "maximal balance"
villain: case-by-case manual asymptotic derivation lagging behind new architectures, optimizers, and implementation quirks
bar: transfer tuned small-scale hyperparameters across width, depth, context, and batch size (<=2x LR shift) without hand-deriving theory
pain: up to 64x optimal LR shift across 17 optimizers (and 32x across batch size) under SP; standard muP hits 2.18 vs 1.64 loss on unmodified HF GPT-Neo at width 2^10
suitors: SP (dies: 4x-64x LR shift, GPT-Neo degrades), Hand-derived muP / CompleteP (dies: misses code quirks like GPT-Neo 2.18 vs 1.64; new proof per axis/opt), AutoInit / Unit Scaling / Modular Norm (dies: init or width/depth only, manual module specs)
dark: NTP keeps finite loss yet collapses updates by D^-1/2; pushing step size larger explodes init terms and targets -> impossible to scale without hand proofs?
turn: every growing size enters a program via sums that grow either incoherently (sqrt K) or coherently (K); imposing |t| ~= x_phi on every nonlinear op recovers muP, CompleteP, and SDE rules (Sec. 3.2-3.5)
tags: ❶ Infer sum-growth scales  ❷ Enforce maximal balance + gauge  ❸ Solve piecewise-linear LP from code
release: <=2x LR shift across 12/12 HF Flax families (35/35 unique rules) and 17/17 optimizers; GPT-Neo 2^10 loss 2.18 -> 1.64; discovers Hyperball D^(-1/2), Muon/Lion B^1, Looped (LR)^(-1)
url: https://github.com/shikaiqiu/automatic-parameterization
-->

# New architectures and optimizers outpace manual scaling proofs
%% beat: hook
![Architecture x optimizer x scaling-axis combinatorial grid outpacing manual derivations](figures/ap_01_hook.png){right 55%}
- Every new model family changes attention, norm, or loop depth
- Matrix optimizers (`Muon`, `SOAP`, `Hyperball`) alter update norms
- Hand-deriving scaling rules per cell bottlenecks pretraining
<!-- notes: 先看问题背景。今天的预训练研究同时在三个维度爆发：左侧蓝色是新架构（常规、循环、线性注意力、MoE、SSM），中间黄色是新优化器（AdamW、Muon、NorMuon、SOAP、Lion、Hyperball），底部红色是扩展轴（宽度 D、深度 L、循环次数 R、上下文 S、批量 B）。传统做法需要为每个组合单独推导渐近理论，已经严重跟不上迭代速度。 -->

# Standard parameterization shifts optimal LR up to 64x
%% beat: stakes
%% big: 64x
%% sub: max optimal LR shift across 17 optimizers under SP (up to 32x across batch size; >=4x on 12 HF families)
%% source: 2-block Transformer, widths 2^6..2^10, char OpenWebText, 1000 steps (arXiv:2612.46437v1, Sec. 4.1-4.4)
<!-- notes: 看标准参数化（SP）带来的代价：在小模型调好的最优学习率，直接放大到更大规模时会发生剧烈漂移。跨 17 种优化器（宽度 2^6 到 2^10）最优 LR 最多偏移 64 倍；跨批量 B=1 到 16 最多偏移 32 倍；在 12 个未经修改的 HuggingFace Flax 模型家族上偏移均至少 4 倍。这意味着盲目照搬超参不仅低效，甚至会直接破坏放大训练。 -->

# Running example: one program holding model, sizes, and optimizer
%% beat: background
![Running example: JAX training program with W0, L hidden blocks (x R), readout w, sizes, and optimizer loop](figures/ap_02_bg_toy.png){full}
<!-- notes: 这是贯穿本报告的运行示例：把整个训练过程看作一段 JAX 程序 fn(params, data, hp)。左虚线框内依次是输入层 W0（D x d_in）、重复 L 次（循环模型再乘 R）的隐藏块 h + gamma * f(W1, kappa)、以及读出层 w（1 x D）；下方黄色条列出待扩展尺寸 D、L、R、S、B、T。右侧绿色框是执行 T 步的优化器循环（Adam 的 eps、Muon 的正交化与 1-beta、权重衰减 lambda）。 -->

# Sizes enter every program as coherent or incoherent sums
%% beat: background
![Incoherent sum scales as sqrt(K) (init matmul, noise) vs coherent sum scales as K (aligned update, drift)](figures/ap_03_bg_sums.png){full}
<!-- notes: 理解 AutoP 只需要抓住一个底层事实：任何尺寸变量进入计算图，本质上都表现为长度为 K 的求和。左侧灰色框是非相干求和：当各项独立（例如初始权重 W0 乘输入 h，或 T 步随机梯度噪声），求和按 sqrt(K) 增长。右侧黄色框是相干求和：当各项对齐（例如训练后更新 dW 乘 h，或 T 步平均梯度漂移），求和按 K 线性增长。 -->

# Suitor 1: SP leaves hyperparameters fixed and drifts 4x-64x
%% beat: suitor
![Standard parameterization copies small-model hp directly to large D, B, L so dW h swamps W0 h](figures/ap_04_suitor_sp.png){right 55%}
- Copies `sigma`, `eta`, `gamma`, `eps` unchanged to larger scale
- Aligned updates `dW h` outgrow or lag behind `W0 h`
- !!Optimum shifts!! `4x-64x` and base-LR loss worsens at scale
<!-- notes: 第一个候选方案是直接沿用标准参数化（SP）。如图，它把小模型（D=64, B=1, L=2）调好的超参原封不动抄到大模型（D=1024, B=16, L=64）。由于不同求和按 sqrt(K) 与 K 以不同速率膨胀，dW h 相对于 W0 h 迅速失衡，导致最优学习率偏移 4 到 64 倍，固定基础 LR 时的验证损失明显恶化。 -->

# Suitor 2: Hand-derived muP misses unmodified code quirks
%% beat: suitor
![Textbook muP assumes standard attn scaling, missing HF GPT-Neo omitting scaling so loss hits 2.18 vs 1.64](figures/ap_05_suitor_mup.png){right 55%}
- Standard `muP` assumes textbook `1/sqrt(d_head)` logit scaling
- HF `GPT-Neo` omits attention scaling inside `Q K^T`
- Unmodified code needs extra `D^-1` on `K`: loss `2.18` vs **1.64**
<!-- notes: 第二个候选方案是套用手工推导的教科书级 muP。但真实代码往往暗藏实现差异：如图右侧，HuggingFace 的 Flax GPT-Neo 没有对 Q K^T 注意力 logits 做缩放。手工 muP 忽略了这一点，在宽度 2^10、基础学习率下损失高达 2.18；而直接分析源代码的 AutoP 自动给 K 投影补上了额外的 D^-1 因子，把损失压回 1.64。 -->

# Suitor 3: Prior auto-scalers cover only init or width/depth
%% beat: suitor
![Table comparing AutoInit (init only), Unit Scaling (manual modules), Modular Norm (width/depth only), and AutoP (all)](figures/ap_06_suitor_autoinit.png){right 55%}
- `AutoInit` propagates init variance only, skipping optimizer steps
- `Unit Scaling` & `Modular Norm` need manual per-module specs
- None derive `beta`, `eps`, `lambda`, `B`, `R`, or `S` from code
<!-- notes: 第三类方案是现有的半自动缩放工具。对照表中可以看到：AutoInit 只推导初始化方差，不管优化器更新；Unit Scaling 需要人工为新算子指定单位方差规则；Modular Norm 虽能处理宽度和深度，但仍需手工定义模块范数，且不覆盖批量 B、循环 R、上下文 S 以及 Adam 的 eps 和动量衰减。只有最后一行 AutoP 直接从程序导出全套规则。 -->

# Villain: manual proofs multiply across arch, opt, and axis
%% beat: villain
![Combinatorial matrix showing solved cells (muP, CompleteP, SDE) vs red unsolved cells (Hyperball, Looped R, Linear Attn, Muon/Lion B)](figures/ap_07_villain.png){full}
> Neither `muP` nor `CompleteP` is wrong: ==case-by-case manual derivation== cannot cover every `(arch, opt, axis)` cell
<!-- notes: 结构性反派浮出水面：并非 muP 或 CompleteP 的数学有误，而是“按组合逐个手推”的方法论存在组合爆炸。左侧矩阵中，绿色格子代表学界花数年逐篇补齐的孤岛（如 Transformer+Adam 的 muP、CompleteP、SDE 批量规则），但右侧和下方大量红格依然空缺——Hyperball 的宽度、循环模型的 R、线性注意力的 S、Muon 和 Lion 的批量规则全都没有公认公式。 -->

# Dilemma: finite loss hides lazy collapse vs exploding scale
%% beat: dark
![Two-horned dilemma: (a) NTP keeps finite loss while dW h vanishes as D^-1/2 vs (b) oversized step blows up init and targets](figures/ap_08_dark_dilemma.png){full}
<!-- notes: 这使自动缩放陷入两难困境。面板 a 显示如果步长压得太小（如神经正切参数化 NTP），最终 loss 依然有限，但隐藏层更新 dW h 相对初始项 W0 h 按 D^-1/2 塌缩，模型退化为懒惰学习；面板 b 显示如果步长放大过猛，激活值膨胀会淹没初始化和目标值，直接触发发散。有没有一个统一判据，能同时锁死稳定性和特征学习？ -->

# Fact: SP shifts optima 4x-64x; AutoP holds shift <=2x
%% beat: observation
![SP vs AutoP maximum optimum shift bounds (4x, 8x, 32x, 64x vs <=2x) and HF GPT-Neo width 2^10 loss (2.18 vs 1.64)](figures/ap_chart_shifts.png){full}
<!-- notes: 第 4 节的实测对比揭示了惊人的一致性。左图（对数刻度）汇总论文报告的最大最优超参偏移：SP 在 12 个 HF 家族上偏移 >=4 倍、AdamW 权重衰减偏移 8 倍、批量 B=1 到 16 最多偏移 32 倍、17 种优化器最多偏移 64 倍，而 AutoP 全部控制在 2 倍以内。右图对比未经修改的 GPT-Neo 在宽度 2^10 处的损失：标准 muP 为 2.18，AutoP 降至 1.64（衍生差值 -0.54）。 -->

# Insight: keep every nonlinear op balanced in the limit
%% beat: insight
![Before: separate theory papers (Tensor Programs, residual, SDE) vs Ours: single maximal balance condition |t| ~= x_phi](figures/ap_09_insight.png){full}
> ==Maximal balance==: as sizes grow, every term `t` entering a nonlinear op `phi` matches `x_phi` (`|t| ~= x_phi`)
<!-- notes: 核心洞察只有一句话：让训练程序在尺寸趋于无穷时的极限，依然是“同一个程序”。在任意两个非线性指令之间，代码只做加减乘；因此只要对每个非线性指令 phi 的输入求和中的每一项 t 都强制执行“最大平衡” |t| ~= x_phi（超越函数如 exp/tanh 取 1，齐次函数如 ReLU/归一化取 |x|），既能自动保证稳定性，又能杜绝任何更新项或初始项消失。 -->

# Three challenges to turn maximal balance into a compiler
%% beat: challenges
- ❶ Track correlated sums across fwd/bwd/opt → ==Abstract Scale & Wick Moments==
- ❷ Pin exact symmetries & non-standard ops → ==Maximal Balance + Activation Gauge==
- ❸ Solve piecewise-linear `max/min` rules automatically → ==Dual-Size Trace & Iterative LP==
<!-- notes: 要把“最大平衡”变成一个真正能吃进任意 JAX 代码、吐出缩放指数的编译器，需要解决三个挑战：挑战一，如何追踪前向、反向和优化器中由共享权重带来的相干相关性；挑战二，如何统一表达各类非线性算子和消除精确缩放对称性；挑战三，面对 HuggingFace 模型里数百个 max/min 分段线性约束，如何在不跑大模型的前提下自动求解。 -->

# Overview: AutoP compiles raw JAX code into scaling exponents
%% beat: overview
![AutoP pipeline: raw JAX code -> (1) Abstract scale + Wick moments -> (2) Maximal balance + gauge -> (3) Iterative LP -> exponents](figures/ap_10_overview.png){full}
<!-- notes: 这是 AutoP 的完整流水线。用户只需提供未修改的 JAX 函数 program_at(sizes) 与基础尺寸。模块 1（黄色，徽章 1）通过抽象值和 Wick 矩推断所有张量与求和项的尺度函数 s_x(s_Omega)；模块 2（蓝色，徽章 2）在每个非线性指令和递推率上施加最大平衡 |t| ~= x_phi 与 rT=Theta(1)，并用激活规范消除对称自由度；模块 3（绿色，徽章 3）通过迭代局部线性规划求解全部超参指数。 -->

# ❶ Naive variance counting misses backward W^T coherence
%% beat: quest
![Quest 1 problem: W^T * grad reuses W0 creating coherent scaling missed by naive sqrt(K); same across D, L, and B](figures/ap_11_q1_prob.png){full}
<!-- notes: 先看挑战一。如果简单把每次矩阵乘都当成独立项乘 sqrt(K)，结果立刻就错了：如图左侧红色框，反向传播中的 W^T * grad 与前向共享同一组高斯初始权重 W0，会产生相干项；右侧黄色框说明同样的问题贯穿所有轴——宽度上的 W0 h vs dW h、深度上的初始分支 vs 对齐更新、批量上的随机噪声 vs 漂移项。 -->

# ❶ Abstract values + Wick moments infer piecewise-linear s_x
%% beat: mechanism
![Quest 1 build 1: tag independent random sources per axis (W0, per-layer weights, i.i.d. examples)](figures/ap_12_q1_mech_s1.png){full}
--
![Quest 1 build 2: propagate scale, mean, and Gaussian source tags using Wick moments](figures/ap_12_q1_mech_s2.png){full}
--
![Quest 1 build 3: emit piecewise-linear exponent functions s_x(s_Omega) via union/product/max/min](figures/ap_12_q1_mech_s3.png){full}
<!-- notes: AutoP 用三步推断尺度函数。第一步，按扩展轴标记独立随机源：宽度对应初始矩阵 W0 的独立高斯元素，深度对应各层权重，批量对应每步独立样本。第二步（蓝色高亮），为每个中间值维护抽象三元组（尺度、均值尺度、对各随机源的依赖），再用 Wick 定理计算矩以准确捕捉 W^T 与 grad 的相干耦合。第三步（绿色），把加法合并项、乘法相乘，得到每个张量尺度 s_x 关于超参指数 s_Omega 的分段线性表达式。 -->

# ❷ Black-box loss misses inner collapse; symmetries break uniqueness
%% beat: quest
![Quest 2 problem: NTP vs muP share finite I/O loss; gamma*W0 rescaling leaves infinite equivalent exponent solutions](figures/ap_13_q2_prob.png){full}
<!-- notes: 挑战二暴露两个微妙陷阱。左框（陷阱 A）：如果只看外部 loss 是否有限，NTP 与 muP 无法区分，因为它们的差异藏在隐藏层激活内部的项尺度比例里——这就是为什么约束必须写在程序指令上。右框（陷阱 B）：网络存在精确缩放对称性，比如把分支系数 gamma 乘 c 同时把权重 W 除以 c，数学上完全等价，会导致方程有无穷多组解。 -->

# ❷ Maximal balance + activation gauge pin a unique rule
%% beat: mechanism
![Quest 2 build 1: collect all nonlinear ops (exp/tanh x_phi=1, ReLU/norm x_phi=|x|, Adam sqrt(v)+eps)](figures/ap_14_q2_mech_s1.png){full}
--
![Quest 2 build 2: enforce |t| ~= x_phi on every term and r*T = Theta(1) on EMA / weight-decay recurrences](figures/ap_14_q2_mech_s2.png){full}
--
![Quest 2 build 3: apply activation gauge (first param output = Theta(1)) and priority fallback for unsatisfiable graphs](figures/ap_14_q2_mech_s3.png){full}
<!-- notes: 挑战二的解法分三步。第一步，收集程序中所有非线性指令（如 exp/tanh 取目标尺度 1，ReLU 和归一化取输入自身尺度 |x|，以及 Adam 的 sqrt(v)+eps）。第二步（蓝色），强制所有输入项满足最大平衡 |t| ~= x_phi，同时把动量平均和权重衰减这类隐式指数递推约束为 rT = Theta(1)。第三步（绿色），引入“激活规范”——令 gamma=1 时每个参数首次作用的输出为 Theta(1)——从而消去全部对称自由度；若无解（如无最终 norm 的残差网），则优先保留更新项。 -->

# ❷ One rule recovers muP, CompleteP, and Adam SDE scaling
%% beat: mechanism
![Three columns showing maximal balance yielding width muP, depth CompleteP (and looped LR^-1), and batch-size SDE rules](figures/ap_15_q2_unify.png){full}
<!-- notes: 看同一条最大平衡公理如何像魔法一样统一三大经典理论。左栏（宽度 D）：由 sigma*sqrt(D)~=1 与 eta*D~=1 直接解出 muP 的 sigma~D^(-1/2)、eta 和 eps~D^(-1)。中栏（深度 L）：单矩阵块解出 Depth-muP 的 L^(-1/2)，带隐藏层的 Transformer 块解出 CompleteP 的 L^(-1)，循环 R 次则自然推广为 (L*R)^(-1)。右栏（批量 B）：固定总 token 时 T~B^(-1)，由 rT=Theta(1) 直接解出 Adam 的 eta~B^(1/2)、eps~B^(-1/2) 以及 1-beta、lambda~B。 -->

# ❸ Max/min rules on real models defeat hand algebra
%% beat: quest
![Quest 3 problem: every sum gives s_(a+b)=max(s_a,s_b) creating piecewise-linear systems across hundreds of HF ops](figures/ap_16_q3_prob.png){full}
<!-- notes: 最后一个挑战是求解复杂度。真实模型（如 HuggingFace Flax 的 GPT-2、LLaMA、Marian）包含数百条指令，每次求和都会引入 max(s_a, s_b) 这样的分段线性关系，根本不可能手写闭式解。同时，AutoP 坚持零标注接口——用户只传原始代码和 base 字典，工具必须自己识别哪些数组维度会随 n 增长。 -->

# ❸ Dual-size tracing + iterative LP solve any JAX program
%% beat: mechanism
![Quest 3 build 1: trace program at two values of n to detect growing array dimensions automatically](figures/ap_17_q3_mech_s1.png){full}
--
![Quest 3 build 2: evaluate s_x and local gradients to freeze active max/min branches into a linear model](figures/ap_17_q3_mech_s2.png){full}
--
![Quest 3 build 3: solve SciPy LP for updated s_Omega and iterate to fixed point](figures/ap_17_q3_mech_s3.png){full}
<!-- notes: AutoP 编译器在纯 CPU 上完成三步求解。第一步，在两个不同的尺寸 n 上追踪 JAX 计算图，对比数组形状差异，自动找出所有随 n 增长的维度。第二步（蓝色），在当前候选指数点 s_Omega 处计算所有约束值及局部梯度，等价于冻结当前激活的 max/min 分支，构建局部线性模型。第三步（绿色），调用 LP 求解器更新 s_Omega，迭代直至所有约束满足；若遇不支持算子则显式报错，绝不静默输出错误规则。 -->

# Putting it together: zero-annotation workflow from code to scale
%% beat: together
![Four-stage workflow: Write unmodified JAX code -> autop() on CPU -> check() diagnostics -> apply(scale) with zero retuning](figures/ap_18_together.png){full}
<!-- notes: 把三个模块拼起来，开发者日常工作流只需四步：第一步，写好常规 JAX 模型与 Optax 优化器，只在小尺寸（如 D=64）调一次基础超参 eta0*；第二步，调用 autop() 在 CPU 上完成双尺寸追踪、Wick 推断、最大平衡与 LP 迭代；第三步，可选调用 check() 审计已有 SP 配置，它会精确定位到导致退化的代码行号；第四步，放大时调用 apply(scale) 一键缩放全部初始尺度、学习率、eps、beta、lambda 和分支系数。 -->

# Evaluation setup and four questions
%% beat: eval-setup
- **Harness**: char OpenWebText (`1K` steps, `2-8` seeds), App. I up to `D=4096`, `B=512`
- **Baselines**: `SP` and textbook `muP` on unmodified HF Flax code
- **Q1**: Width rules on unmodified HF families? (Sec. 4.1)
- **Q2**: `17` optimizers & new rules? (Sec. 4.2, 4.4)
- **Q3**: Depth, loops, context, batch size? (Sec. 4.3-4.4)
- **Q4**: CPU solve time & failure modes? (App. D, F, I)
<!-- notes: 评估围绕四个问题展开。主力实验使用 JAX AutoP，在字符级 OpenWebText 上训练 1 到 2 块 Transformer（1000 步、2 到 8 个随机种子），并在附录 I 扩展到宽度 4096、批量 512、4 块 BPE GPT-2/LLaMA、MoE、AdaMuon 与 Monarch 架构。我们依次检验 HF 家族宽度迁移、17 种优化器与新规则发现、深度/循环/上下文/批量扩展，以及 CPU 求解耗时与明确失效边界。 -->

# AutoP discovers Hyperball D^-1/2, Muon B^1, and Lion B^1
%% beat: result
![Horizontal bars of AutoP batch-size LR exponents (Adagrad 0, Adam 0.5, Muon 1, Lion 1, SGD 1, NovoGrad 1.5, SGD-M 2) and key arch/opt exponents](figures/ap_chart_exponents.png){full}
<!-- notes: 这张图汇总 AutoP 无需人工推导便自动发现（及复现）的关键指数。左图是固定总 token 预算下的批量大小 LR 指数 s（eta ~ B^s）：除了复现 Adam 的 sqrt(B) 与 SGD 的 B^1，它还给出 Muon 与 Lion 的线性规则 B^1（因为正交化或符号更新不除以噪声估计），Adagrad 为 B^0，NovoGrad 为 B^(3/2)，不含 (1-beta) 因子的 Optax SGD-M 则给出 B^2。右图显示 Hyperball 宽度规则（eta~D^(-1/2), r~D^(1/2)）、CompleteP 与循环模型 (L*R)^(-1)、以及线性注意力 kappa~S^(-1)。 -->

# 35/35 HF families, 17/17 optimizers, and 667 unit tests pass
%% beat: result
![Bar chart of verification counts (667 unit tests, 155 suite, 35 HF rules, 48 AdamW cfgs, 17 opts, 12 trained HF families) and CPU solve times](figures/ap_chart_validation.png){full}
<!-- notes: 左图（对数刻度）验证 AutoP 的工程完备性：通过 667 个手推指数单元测试和 155 个验证套件程序；对 HuggingFace Transformers 中全部 35 个未修改 Flax 模型家族都找到了唯一缩放规则，其中实际训练的 12 个家族（含 GPT-2、LLaMA、BERT、ViT）和 17 种优化器在宽度 2^6 到 2^10 上全部实现 <=2 倍的学习率迁移；48 组随机 AdamW 超参配置也能从 B=1 整体迁移到 B=16。右图显示单核 CPU 求解只需数秒（基础示例）到 40 秒（GPT-2），最大的 Marian 为 10 分钟。 -->

# Scales reach D=4096, B=512; known gaps explicit
%% beat: overhead
![Tested scale span ratios (width 2^6->4096, depth 2->64, batch 16->512) alongside explicit list of non-transfers and gaps](figures/ap_chart_limits.png){full}
<!-- notes: 坦诚呈现评估边界和已知失效案例。柱状图列出已测试的缩放跨度：常规实验宽度 16x（64 到 1024）、深度 32x（2 到 64 块）、批量 16x（1 到 16）；附录 I 扩展至宽度 64x（最高 4096）和批量 32x（16 到 512，含 Muon）。右侧红框列出论文明确披露的局限：ADOPT（B=1）和 Adamax 的 LR 未能迁移；Shampoo 在最大宽度 2^10 下基础 LR 退化；超过临界批量后损失必然上升；尚不支持随数据量（Chinchilla token 轴）同步扩展；且目前仅有 JAX 实现（<0.13），尚未在 >=1B 多万亿 token 模型上验证。 -->

# Summary: AutoP automates scaling rules from training code
%% beat: summary
- **Pain**: `SP` shifts LR up to **64x**; `muP` hits **2.18** vs **1.64** (`GPT-Neo`)
- **Insight**: ==maximal balance== (`|t| ~= x_phi`) unifies `muP`, `CompleteP`, SDE
- ❶ Wick · ❷ Gauge · ❸ LP → **35/35** HF, **17/17** opts (`<=2x`)
- **Limits**: no token-axis rule; `ADOPT`/`Adamax` fail; JAX-only
- `github.com/shikaiqiu/automatic-parameterization` · NeurIPS 2026
<!-- notes: 总结全篇。面对新架构和新优化器下高达 64 倍的学习率漂移（以及 GPT-Neo 上手工 muP 的 2.18 vs 1.64 损失退化），AutoP 提出统一的“最大平衡”公理：在程序每个非线性指令输入处保持所有求和项量级相当。通过 Wick 矩尺度推断、激活规范与迭代 LP，它在全部 35 个 HF Flax 家族找到唯一规则、17 种优化器实现 <=2 倍迁移，并自动发现 Hyperball D^(-1/2)、Muon/Lion B^1 和循环模型 (LR)^(-1) 等新规则。后续最值得关注的是数据量扩展轴与 >=1B PyTorch/Megatron 落地。 -->
