---
title: "Angle-Scheduled Muon: Replacing Implicit Step Decay"
authors: "Chengxiang Huang, Haopeng Zhang, Rui Dai, Kaikui Liu, Xiangxiang Chu, Piotr Koniusz"
affiliations: "Amap (Alibaba Group) · UNSW Sydney · CSIRO Data61"
venue: "ICLR 2027 (accepted) · arXiv:2612.34357v1"
url: "github.com/AMAP-ML/ASM"
theme: light
font: Liberation Sans
accent: "#1F4E79"
problem: "#C00000"
good: "#2E7D32"
page_numbers: true
minutes: 15
---

<!-- story:
plot: P2 unnoticed fact (+ P1 indictment of LR-only schedules for Muon)
mcguffin: "explicit angular-step schedule"
villain: scale-blind fixed-norm updates under growing weights (Muon fixes ||dW|| while ||W|| grows 2.501x)
bar: follow a practitioner-chosen relative step schedule uniformly across all matrices with zero extra orthogonalization
pain: -59.2% implicit angular step decay at constant LR on 127M GPT (||W||_F grew 2.501x; median -58.9%, range 47.0%-70.9% across 144 matrices)
suitors: scalar LR schedule (dies: 3.1928 vs 3.1728, cannot track 144 uneven drift rates), stronger weight decay (dies: lambda 0.01->0.1 worsens NLL 3.2068->3.2192), reparameterized AngularMuown (dies: worse on every task, +0.119 NLL at 300M)
dark: raising eta_t fails per-matrix drift, raising WD corrupts regularization (and blows up ASM at 0.1), scaling Muon 1.5x stalls (3.1976->3.1954)
turn: Eq. 4 decomposition proves ||Y||_F is nearly constant so weight growth alone drives decay; Sec D.3 shows mechanism shifts NLL <=0.009 while schedule shifts 0.035-0.140
tags: ❶ Per-matrix norm rescaling  ❷ Explicit power-law angular schedule  ❸ Low-overhead drop-in & CUDA Graph replay
release: 300M FineWeb NLL 3.0086->2.8725 (-0.136), 170M time-to-Muon-end -27.8% (539.9 vs 747.4 min, -29.2% tokens), +0.88% step time at 300M, CUDA Graph +0.94% on ViT-S/16
url: https://github.com/AMAP-ML/ASM
-->

# Muon fixes update norm, not relative weight rotation
%% beat: hook
![Same update norm rotates a grown weight matrix far less](figures/asm_00_hook.png){right 55%}
- Muon orthogonalizes momentum for every hidden matrix
- Update length stays fixed by learning rate `eta_t`
- Growing `||W||_F` silently shrinks rotation angle `r_t`
<!-- notes: Muon 已经成为训练大语言模型时 AdamW 的强劲替代方案，它对动量做 Newton-Schulz 正交化，让每次矩阵更新的绝对长度基本固定。但看右侧几何示意图：当权重矩阵范数还是 10 时，同样长度的更新能转动很大角度；等到训练后期权重范数翻倍到 20，完全相同的更新只能转出一半的角度。这就是本文揭示的隐式步长衰减。 -->

# Constant LR silently decays Muon angular step by 59.2%
%% beat: stakes
%% big: -59.2%
%% sub: global angular step drop during the constant-LR plateau on 127M GPT (||W||_F grew 2.501x)
%% source: Huang et al., ICLR 2027 (arXiv:2612.34357v1), Sec C / C.1 diagnostic run
<!-- notes: 在 127M GPT 的恒定学习率平台期实测中，虽然实践者把学习率钉死不变，Muon 的全局角度步长 r_t = ||dW||_F / ||W||_F 却自己悄悄跌掉了 59.2%，原因是权重范数暴涨了 2.501 倍。也就是说，模型实际走过的有效步长曲线根本不是你写进配置表里的那条调度曲线，而是被权重增长暗中劫持的。 -->

# Running example: 144 hidden matrices vs non-matrix AdamW
%% beat: background
![Running example: W_q, W_k, W_ffn updated by Muon; embeds/norms by AdamW](figures/asm_01_bg_toy.png){full}
<!-- notes: 这是全篇沿用的运行示例。一个 127M Transformer 中共有 144 个隐藏层权重矩阵交给 Muon 更新，我们用三个代表性对象 W_q、W_k 和 W_ffn 来跟踪它们各自不同的权重增长速率。而右侧的 embedding、输出头、归一化层和偏置继续走标准 AdamW，ASM 完全不碰这些非矩阵参数。 -->

# Exact decomposition isolates weight growth as the culprit
%% beat: background
![Eq. 4 log-ratio decomposition into LR, direction norm, and weight growth](figures/asm_02_bg_decomp.png){full}
<!-- notes: 论文给出 Eq. 4 的精确对数比分解：相邻两步角度步长的变化等于三项之和——第一项是学习率比值，在恒定平台期为零；第二项是正交化方向 Y 的范数比值，由于 Newton-Schulz 把奇异值压向 1，这一项几乎为零；第三项是负的权重范数增长率。只要权重在长大，第三项就为负，直接导致隐式步长衰减。 -->

# One global LR multiplier misses uneven matrix drift
%% beat: suitor
![Suitor 1: single scalar eta_t overshoots W_q and starves W_ffn](figures/asm_03_suitor_lr.png){right 55%}
- Single `eta_t` hits all 144 matrices identically
- `W_q`, `W_k`, `W_ffn` grow at unknown, different rates
- !!Table 3: global mult trails per-matrix by 0.020 NLL!!
<!-- notes: 第一个朴素补救办法是只改全局标量学习率曲线 eta_t 去抵消衰减。但图中清楚展示了问题：W_q 增长慢、W_k 适中、W_ffn 增长最快，一条全局倍率曲线顾得了中间的 W_k，就会让 W_q 步子过大而 W_ffn 依然萎缩。况且不同层的增长速率事先未知，根本没法提前手写补偿曲线。 -->

# Raising weight decay ties step size to regularization
%% beat: suitor
![Suitor 2: raising lambda shrinks ||W|| but over-regularizes weights](figures/asm_04_suitor_wd.png){right 55%}
- Larger `lambda` shrinks `||W||_F` and raises the floor
- At 127M (`lr=0.01`), `lambda: 0.01->0.1` stops the drop
- !!NLL worsens 3.2068 -> 3.2192!! (step tied to reg)
<!-- notes: 第二个思路是加大解耦权重衰减 lambda，靠压住权重范数来维持角度步长。实测确实能刹住衰减，但在 127M、学习率 0.01 的对照里，把 lambda 从 0.01 拉高到 0.1 反而让最终验证 NLL 从 3.2068 恶化到 3.2192。原因很直白：它把步长控制和正则化强度死死绑在一起，而且最终停在哪个平衡点完全不由调度者决定。 -->

# Reparameterizing weights lags ASM on every workload
%% beat: suitor
![Suitor 3: AngularMuown splits row magnitudes g and unit directions V](figures/asm_05_suitor_muown.png){right 55%}
- `AngularMuown` splits `W` into row mags + unit dirs
- Requires changing model parameterization & optimizer
- !!Worse than ASM on all 5 tasks!! (`+0.119` at 300M)
<!-- notes: 最接近的同期工作是 AngularMuown，它把每个权重矩阵显式拆成行幅值 g 和单位方向 V 两个参数组分别优化。这样做虽然也让角度步长显式化了，却必须改动模型参数化，没法直接即插即用到现有 Muon 配方里。更重要的是，实验显示在全部 5 个负载上它都落后于不改参数化的 ASM，300M 时差距达 0.119 NLL。 -->

# Villain: scale-blind updates under drifting weight norms
%% beat: villain
![Villain: fixed ||dW||, drifting ||W||, zero norm feedback](figures/asm_06_villain.png){full}
> Neither AdamW nor Newton-Schulz is broken: ==no norm feedback== lets weight growth hijack LR
<!-- notes: 现在把结构性反派彻底剥出来：标准 Muon 只看学习率和矩阵形状来定绝对更新长度 ||dW||，既不读当前权重范数 ||W||，也没法预知每个矩阵未来的生长速度。这种无反馈的固定长度机制撞上持续生长的权重，结果就是训练的真实步长调度被权重增长默默重写了。 -->

# Global boost, high WD, and reparameterization all stall
%% beat: dark
![Dark moment: three-way pinch fails to prescribe clean angular schedule](figures/asm_07_dark.png){full}
<!-- notes: 这把研究者逼进了三面夹击的死角。左边面板 a：单纯把 Muon 步长放大 1.5 倍，127M NLL 几乎纹丝不动（3.1976 到 3.1954）；中间面板 b：加权衰减会破坏正则化，甚至在 ASM 上 lambda=0.1 直接发散到 3.5613；右边面板 c：拆参数重参数化既麻烦又掉点。难道只能忍受随机漂移的隐式衰减？ -->

# Measured fact: drift spans 47%–71%; schedule dominates 4–15x
%% beat: observation
![144-matrix drift spread and Sec D.3 mechanism vs schedule change](figures/asm_chart_drift.png){full}
<!-- notes: 两个定量诊断指明了破局方向。左图看 127M 模型的 144 个矩阵在 500 到 12,800 步间的角度步长跌幅：最小值 47.0%，中位数 58.9%，全局 59.2%，最大值高达 70.9%，差异极度悬殊。右图是附录 D.3 的核心发现：改变更新机制（自由范数加 WD 对比固定范数）最多只移动 0.009 NLL，而切换角度调度却能带来 0.035 到 0.140 NLL 的巨大改善！ -->

# Insight: keep direction Y, rescale length to theta_t ||W||
%% beat: insight
![Before: fixed dW=-c*eta*Y vs ASM: dW=-theta*(||W||/||Y||)*Y](figures/asm_08_insight.png){full}
> ==Explicit angular-step schedule== cancels `||W||` growth with two norms and one scalar
<!-- notes: 因此核心洞察非常干脆：既然真正起作用的是角度调度形状，我们根本不需要重参数化或额外的 Newton-Schulz 计算。右侧对比左侧：保留 Muon 原本的动量和正交化方向 Y，只把更新长度替换成 theta_t 乘以当前 ||W||_F 再除以实测 ||Y||_F。权重范数当场约掉，所有矩阵在任何时刻都严格服从同一个目标角步长 theta_t。 -->

# Three challenges to deploy explicit angular scheduling
%% beat: challenges
- ❶ Guarantee exact `theta_t` per matrix under finite-step NS → ==Per-Matrix Norm Rescaling==
- ❷ Preserve recipe warmup/anneal with chosen decay shape → ==Power-Law Angular Schedule==
- ❸ Keep per-step cost near zero without rounding drift → ==CUDA Graph Replay==

# ASM plugs directly between Newton-Schulz and weight step
%% beat: overview
![ASM drop-in pipeline with tags 1, 2, 3 and AdamW bypass](figures/asm_09_overview.png){full}
<!-- notes: 总览图展示了 ASM 在现有训练循环里的极简插入位置。左侧动量与 Newton-Schulz 保持完全原样，产出方向 Y；接着依次通过挑战一的逐矩阵范数重缩放、挑战二的显式功率律调度 theta_t，最后进入挑战三的 CUDA Graph 保序回放并接回原有的权重衰减或范数投影。全过程零额外优化器状态，也不改 embedding 和归一化层的 AdamW。 -->

# ❶ Fixed step coefficient yields uneven rotation across layers
%% beat: quest
![Quest 1 problem: W_q, W_k, W_ffn drift differently under fixed step](figures/asm_10_q1_prob.png){full}
<!-- notes: 进入挑战一：在运行示例的三个矩阵 W_q、W_k、W_ffn 上，虽然大家共享相同的学习率系数，但 W_k 长得慢所以相对步长偏大，W_ffn 长得最快所以相对步长被严重压扁。而且工业界常用有限步 Newton-Schulz 迭代，输出的 Y 范数本身也存在细微偏差，怎么在每一步精确锁定每个矩阵的角度步长？ -->

# ❶ Per-matrix rescaling cancels ||W|| and NS norm error
%% beat: mechanism
![Quest 1 step 1: weight W and NS output Y inputs](figures/asm_11_q1_mech_s1.png){full}
--
![Quest 1 step 2: compute two Frobenius norms](figures/asm_11_q1_mech_s2.png){full}
--
![Quest 1 step 3: scalar rescale enforces exact theta_t](figures/asm_11_q1_mech_s3.png){full}
<!-- notes: 分三步看逐矩阵重缩放。第一步读取当前步前权重 W_(i,t) 与有限步 NS 输出 Y_(i,t)，遇零则跳过更新；第二步算出两个实测 Frobenius 范数的比值 s_i = ||W||_F / ||Y||_F；第三步直接乘以 -theta_t * s_i * Y。注意正因为用的是实测 ||Y||_F，有限步 NS 的近似误差完全不会污染更新长度，只影响方向，从而严格保证 WD 之前的 ||dW||_F / ||W||_F 等于 theta_t。 -->

# ❷ Flat angle misses annealing; implicit decay is blind
%% beat: quest
![Quest 2 problem: flat b=0 hurts end, implicit curve is arbitrary](figures/asm_12_q2_prob.png){full}
<!-- notes: 看挑战二：把角度步长拉平不动（b=0）行不行？附录消融证明不行，去掉后期衰减会让 127M 的 NLL 从 3.1798 退化到 3.2071。而继续沿用 Muon 隐式衰减又不透明、不可控。我们需要一条既尊重原始配方预热和退火形状 q(t)，又允许显式选择上升和衰减斜率的调度曲线。 -->

# ❷ Power-law schedule keeps q(t) and adds chosen decay
%% beat: mechanism
![Quest 2 step 1: base recipe LR shape q(t)](figures/asm_13_q2_mech_s1.png){full}
--
![Quest 2 step 2: rising branch (t/t_p)^a before t_p](figures/asm_13_q2_mech_s2.png){full}
--
![Quest 2 step 3: decay branch (t/t_p)^(-b) and shared hyperparams](figures/asm_13_q2_mech_s3.png){full}
<!-- notes: ASM 构造的显式调度公式由三步拼成。第一步保留原配方（WSD 或余弦）的学习率形状归一化因子 q(t)/q(t_p)，天然继承预热与最终退火；第二步在过渡步 t_p 前乘上 (t/t_p)^a 构成上升段（消融表明去掉它影响极小）；第三步在 t_p 后乘上 (t/t_p)^(-b) 塑造可控衰减。右侧列出了 127M 与 300M 共享的超参：θ_peak=0.016、t_p=2000、a=0.46，仅 b 从 1.0 微调到 1.2。 -->

# ❸ Serial norm scaling adds launch overhead; batching drifts
%% beat: quest
![Quest 3 problem: serial launch gap vs batched-norm rounding shift](figures/asm_14_q3_prob.png){full}
<!-- notes: 第三个挑战来自开源仓库 AMAP-ML/ASM 的实测工程排查。在 ImageNet-100 ViT-S/16 自监督预训练里，逐矩阵串行执行 48 次 Python 范数与重缩放虽然精度最高，却因大量小算子发射开销让每步慢了 9.5%。但如果为了提速把同形状矩阵强行拼成 batched 计算，GPU 归约舍入变化会让 48 个矩阵中有 8 个范数发生偏移，连带改变 20 个缩放投影结果，三个随机种子全部掉点。 -->

# ❸ CUDA Graph replay cuts launch cost with exact parity
%% beat: mechanism
![Quest 3 step 1: capture 48 matrix ops once](figures/asm_15_q3_mech_s1.png){full}
--
![Quest 3 step 2: copy grads and theta_t then replay](figures/asm_15_q3_mech_s2.png){full}
--
![Quest 3 step 3: exact parity and single-GPU FP32 limits](figures/asm_15_q3_mech_s3.png){full}
<!-- notes: 官方仓库的解法很巧妙：既然掉点来自改变矩阵执行与归约顺序，就用 CUDA Graph 在不改动顺序的前提下消除发射开销。第一步在 epoch 0 前按串行原序把 48 个矩阵更新完整录进计算图；第二步每步只需拷入新梯度和标量 theta_t，调一次 graph.replay()；第三步在 300 步合成测试中实现最大绝对误差 0，完整 200 轮 600 条 epoch 损失全部对齐。同时底部明确标注边界：目前仅支持单卡、固定连续 FP32 矩阵和密集梯度。 -->

# Putting it together: one ASM + AdamW training step
%% beat: together
![End-to-end ASM step: matrix branch vs unchanged AdamW branch](figures/asm_16_together.png){full}
<!-- notes: 把三个部分拼在一起看单步训练流：上方隐藏矩阵 W_q、W_k、W_ffn 走原本的动量与 Newton-Schulz，插入一次范数重缩放把更新长度锁死在 theta_t * ||W||_F，再按原配方做解耦 WD 或范数投影；下方 embedding、输出头、norm 和 bias 继续走标准 AdamW。整个改动无需增加任何优化器状态显存，也不用多跑一遍正交化。 -->

# Evaluation setup, scope, and four questions
%% beat: eval
- **LM**: FineWeb GPT-127M & 300M (WSD, 3 seeds); 170M Llama (cosine, 10B tok, 1 seed)
- **Vision**: CIFAR-100 ResNet-50 / ViT-S (3 seeds); ImageNet-100 ViT-S/16 H20 (3 seeds)
- **Q1** FineWeb NLL?  **Q2** Vision & 170M speed?  **Q3** 2x2 ablation?  **Q4** Cost?
<!-- notes: 实验设计涵盖四个维度：语言模型主表在 FineWeb 上训练 GPT-127M 和 300M（WSD 调度，3 个种子）；迁移测试用另一套分词器和余弦调度训练 170M Llama 风格模型 10B token（单种子）；视觉从头训练测 CIFAR-100 上的 ResNet-50 和 ViT-S；系统开销测 Table 5 以及仓库补充的 H20 ImageNet-100 研究。注意最大语言模型规模仅为 300M，尚无 ≥1B 规模验证。 -->

# ASM lowers FineWeb NLL by 0.136 at 300M vs Muon
%% beat: result
![Table 1 FineWeb GPT-127M and 300M validation NLL across 9 optimizers](figures/asm_chart_fineweb.png){full}
> **300M gap (-0.136) is 4.7x the 127M gap (-0.029)** — far above max table std (0.007)
<!-- notes: 回答 Q1，这张图完整重绘了论文表 1 的全部 9 种优化器（3 种子均值加标准差）。在 127M 上，ASM 达到 3.1728，领先 Muon 0.029、领先次优 DynMuon 0.020；到了 300M，优势非但没有衰减，反而大幅拉宽到 2.8725，领先 Muon 0.136、领先 DynMuon 0.118、领先 AngularMuown 0.119，远超表内最大标准差 0.007。同时附录 D.6 确认 127M 和 300M 第 2000 步隐式衰减几乎相同（5.0x vs 5.1x），所以更宽增益并非因为衰减更狠。 -->

# ASM wins CIFAR-100 and cuts 170M time-to-target 27.8%
%% beat: result
![CIFAR-100 top-1 accuracy and 170M cosine wall-clock time to 3 targets](figures/asm_chart_vision_170m.png){full}
> At loss `3.0258` (Muon end): `7.078B` vs `9.998B` tok (`-29.2%`); **early target trails +3.9%**
<!-- notes: 回答 Q2。左图是 CIFAR-100 从头训练：ResNet-50 达 81.26%（超 Muon 3.54 点），ViT-S 达 73.03%（超 Muon 1.73 点），交叉熵同样最低（0.789 和 1.155）。右图非常诚实地展示了 170M 余弦配方的三个事后选定目标：在早期目标 3.1167 上 ASM 反而慢 3.9%，中期反超 15.5%，直到 Muon 终点 3.0258 处实现省时 27.8%（539.9 vs 747.4 分钟）、省 token 29.2%。但注意这是单种子结果，且跑完完整 10B token ASM 实际多花 16.7 分钟（+2.23% 派生）。 -->

# 2x2 ablation separates shape (-0.028) and per-matrix (-0.024)
%% beat: result
![Table 3 2x2 matched-budget ablation and WD / b=0 controls](figures/asm_chart_ablation.png){full}
> Combined gain is **-0.048** (`3.2207 -> 3.1728`); `b=0` hurts `+0.027`; `lambda=0.1` blows up
<!-- notes: 回答 Q3，检验增益到底从哪来。左图固定相同的平方角度步长预算做 2×2 消融：仅把全局倍率换成逐矩阵控制降 0.024（3.2207→3.1964），仅把 LR 形状换成 ASM 功率律降 0.028（3.2207→3.1928），两者叠加共降 0.048 达 3.1728；而把普通 Muon 暴力放大 1.5 倍只有 3.1954，排除大步长假设。右图展示附录单种子对照：去掉衰减（b=0）退化到 3.2071；ASM 下 lambda=0 与 0.01 几乎一致，但 lambda=0.1 炸到 3.5613（图内截断标注）。 -->

# Step overhead falls to 0.88% at 300M; CUDA Graph keeps 0.94%
%% beat: result
![Table 5 step overhead and ImageNet-100 ViT-S/16 CUDA Graph Pareto](figures/asm_chart_overhead.png){full}
> Peak memory unchanged (`22.94 GiB` at 300M); replay cuts optimizer-only `29.96 -> 9.98 ms`
<!-- notes: 回答 Q4。左图可见：由于额外工作只是每个矩阵两次范数加一次缩放，不随 batch 增大，127M 上的中位单步开销是 +2.46%，到 300M 就降到了 +0.88%（显存稳稳停在 22.94 GiB）。右图是仓库补充的 ImageNet-100 H20 三种子实验：Grouped 分组版虽快到 142.1 ms 但准确率掉到 68.04%；CUDA Graph 回放从串行 160.1 ms 压到 147.6 ms（-7.82%），保住 68.51% 线性准确率，仅比官方 Muon original 慢 0.94% 且高出 0.17 点（3 个种子赢 2 个：+0.38、-0.06、+0.20）。 -->

# Summary: explicit angle schedule unlocks drop-in gains
%% beat: summary
%% qr: https://github.com/AMAP-ML/ASM
- **Result**: `-59.2%` drift -> exact `theta_t`; **-0.136** at 300M
- ❶ **Norm rescale**: cancels `||W||` & NS error (`0` state)
- ❷ **Schedule**: `-27.8%` 170M target (`+3.9%` early)
- ❸ **Cost**: `+0.88%` 300M; CG `+0.94%` ViT-S/16
- **Limits**: max 300M LM, 1-seed App.D, CG 1-GPU FP32
<!-- notes: 总结全篇：ASM 用极其克制的即插即用改动——只改更新长度不改方向——把 Muon 暗中被权重增长支配的隐式步长衰减，换成可预测、逐矩阵精确兑现的显式功率律调度，在 300M 语言模型和视觉任务上全面领先且仅增不到 1% 的耗时。同时也请留意边界：尚无 ≥1B 规模验证，CUDA Graph 暂仅支持单卡 FP32，且仓库说明尚未用新打包代码完整复现论文全部实验。扫描二维码直达代码库。 -->
