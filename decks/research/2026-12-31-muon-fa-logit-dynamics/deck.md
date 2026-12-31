---
title: "Demystifying Maximum Attention-Logit Dynamics in Muon Training"
subtitle: "Why BF16 FlashAttention Output Rounding Drives Late-Stage Logit Growth"
authors: "Tianyu Ruan, Fengzhuo Zhang, Shenggui Li, Shuche Wang, Tianwei Zhang*, Shihua Zhang*"
affiliations: "NTU CCDS · AMSS CAS · NUS · A*STAR CFAR"
venue: "arXiv:2612.46356 (ICLR 2027 sub. #37167)"
url: "arxiv.org/abs/2612.46356"
theme: light
font: FreeSans
accent: "#1F4E79"
problem: "#C00000"
good: "#2E7D32"
page_numbers: true
minutes: 15
---

<!-- story:
plot: P5 root-cause detective (exonerate Math-16/32, FA-32, and collapse; unmask BF16 FlashAttention stored-O rounding)
mcguffin: "rank-one output-rounding drift"
villain: BF16 storage truncation of FlashAttention output O creates row bias Delta D_i that propagates into persistent rank-1 Q/K gradient errors amplified by Muon NS5
bar: keep late-stage Logit_max controlled during BF16 FlashAttention Muon training without degrading validation loss
pain: Logit_max hits 46,720 ± 9,382 (RoPE FA-16) and 156,672 ± 2,896 (NoPE FA-16) at step 10,000, and 3.46e5 at 20,000 steps (124M GPT-2, FineWeb)
suitors: QK-Norm (dies: worst val loss 3.3251 RoPE / 3.3825 NoPE), QK-Clip (dies: higher val loss 3.3155 RoPE / 3.3683 NoPE, treats symptom only), Qiu & Yao 2025 FA patch (dies: frequent numerical issues, excluded)
dark: fast BF16 FA-16 drifts logits upward, while QK-Norm/QK-Clip/FA-32 hurt validation loss or speed -> impossible?
turn: excess growth occurs ONLY with FA-16 (not Math-16, Math-32, or FA-32); stored O is the dominant source (Sec. 3.1-3.2, App. C.1)
tags: ❶ Localize rounding source to O  ❷ Block coherent rank-1 drift  ❸ Upgrade O (and P) precision selectively
release: Logit_max drops to 996 ± 40 (RoPE, derived ~46.9x lower, val loss 3.3120) and 1,284 ± 6 (NoPE, derived ~122.0x lower, val loss 3.3667) with O32+P32
url: https://arxiv.org/abs/2612.46356
-->

# Muon accelerates pretraining, yet late logits suddenly spike
%% beat: hook
![Muon + BF16 FlashAttention triggers late-stage logit growth in Head H7](figures/d1_01_hook.png){right 55%}
- Matrix orthogonalization (`NS5`) powers Kimi K2 & DeepSeek-era runs
- Late-stage attention logits climb far above baseline trajectories
- !!Root cause unclear!! — blamed on Muon itself so far
<!-- notes: 先从大家熟悉的背景切入：Muon 通过 Newton-Schulz 正交化（NS5）在预训练中展现出显著效率优势，但配合 BF16 FlashAttention 训练到后期时，如图中 Head H7 曲线所示，最大注意力 logit 会突然偏离灰色参考轨迹并急剧拉升。业界此前普遍归咎于 Muon 本身并直接打补丁，本文追问这一现象的真正源头到底在哪里。 -->

# BF16 FlashAttention pushes Logit_max to 46,720 at step 10K
%% beat: stakes
%% big: 46,720
%% sub: RoPE FA-16 Logit_max at step 10,000 (±9,382; NoPE hits 156,672 ± 2,896; 20K steps reaches 3.46e5)
%% source: 124M GPT-2 on FineWeb, 5 seeds mean ± std (arXiv:2612.46356, Tables 1 & 2, Sec. 3.1)
<!-- notes: 看定量冲击：在 124M GPT-2 FineWeb 训练、5 个随机种子下，第 10,000 步时 RoPE FA-16 的最大 logit 均值高达 46,720（标准差 9,382），继续跑到第 20,000 步更升至 3.46e5；NoPE FA-16 在第 10,000 步甚至达到 156,672。而高精度参考轨迹仅仅停留在 10^3 量级。 -->

# Running example: Head H7 maps five tokens to stored O
%% beat: background
![Toy Head H7 with tokens The, ., newline, ,, cat flowing through W_Q, W_K, W_V, FlashAttn, and Muon NS5](figures/d1_02_bg_toy.png){full}
<!-- notes: 这是贯穿全篇的运行示例：124M GPT-2 RoPE 模型中的单个注意力头 H7。左侧输入五个代表性 token：x1 为 "The"，x2 为 "."，x3 为换行符 "\n"，x4 为 ","，x5 为 "cat"，其中三个高频标点用黄色标出。它们经 W_Q、W_K、W_V 投影后送入 FlashAttention 计算得分 S、概率 P 与输出 O；O 被写入显存供反向传播使用，最终产生梯度 G_Q 和 G_K 交给 Muon NS5 更新。 -->

# FlashAttention backward relies on stored O instead of P
%% beat: background
![FlashAttention backward saves Q, K, V, L, O in HBM, recomputes P, computes D_i = <dO_i, O_i>](figures/d1_03_bg_fa_bwd.png){full}
<!-- notes: 观察 FlashAttention 反向传播的关键差异。为了节省显存，前向过程并不保存注意力概率矩阵 P，而是将 Q、K、V、logsumexp L 以及红色框标记的 BF16 输出张量 O 存入 HBM。反向时，内核从 Q、K、L 重算 P，同时利用上游梯度 dO 和保存的 O 计算行标量修正项 D_i = <dO_i, O_i>，再代入 softmax 反向公式 dS_ij = P_ij(dP_ij - D_i)，最终回传给 dQ、dK 与权重梯度 G_Q、G_K。 -->

# Exoneration: Math-16, Math-32, and FA-32 show no excess spike
%% beat: suitor
![2x2 precision matrix: Math-32, Math-16, and FA-32 stay on baseline curve; only FA-16 spikes](figures/d1_04_suitor_baselines.png){right 55%}
- `Math-16`, `Math-32`, and `FA-32` share one `~10^3` curve
- Excess growth appears **only** in `FA-16` (BF16 FlashAttn)
- Exact `FA-32`/`Math-16` rows omitted from truncated HTML excerpt
<!-- notes: 第一步排查嫌疑人：作者搭建了 2x2 精度对照矩阵（纵轴 Math 显式计算 vs FlashAttention，横轴 FP32 vs BF16）。出乎意料的是，右上角 Math-16、左上角 Math-32 以及左下角 FA-32 这三格全部贴合同一条约 10^3 的基础曲线，唯有右下角 BF16 FlashAttention（FA-16）出现显著的超额 logit 增长。这直接排除了“Muon 自身必然发散”的猜测。 -->

# Excess logit growth is decoupled from training collapse
%% beat: suitor
![Collapse vs non-collapse Logit_max milestones and 124M Vanilla FA-16 RoPE vs NoPE bars](figures/d1_chart_collapse.png){full}
<!-- notes: 第二个常见误解是把 logit 飙升等同于训练崩溃。左图对比了已验证的关键节点：Qiu & Yao (2025) 的崩溃运行在第 2,340 步 loss 骤升时，最大 logit 才约 1.5e4（10^7 出现在失败之后）；而本文 RoPE FA-16 在第 10,000 步达 4.67e4、第 20,000 步达 3.46e5 仍全程稳定收敛。右图给出 5 种子实测值：NoPE 比 RoPE 高出三倍以上。 -->

# Suitor QK-Norm clamps logits to 62 but hurts loss most
%% beat: suitor
![QK-Norm places RMSNorm on Q and K before scoring, restricting capacity and hurting val loss](figures/d1_05_suitor_qknorm.png){right 55%}
- `RMSNorm` clamps `Q/K` norms before attention scoring
- Cuts `Logit_max` to `62` (RoPE) / `64` (NoPE)
- !!Worst val loss!!: `3.3251` (RoPE) / `3.3825` (NoPE)
<!-- notes: 再看现有两种缓解方案。首先是 QK-Norm：如图在 W_Q x 和 W_K x 输出端强行插入 RMSNorm，虽然能把最大 logit 死死按在 62（RoPE）和 64（NoPE），但限制了注意力头自由缩放锋利度的表达能力，导致验证损失在所有对比方法中垫底（RoPE 3.3251，标准差高达 0.0244；NoPE 3.3825）。 -->

# Suitor QK-Clip treats the symptom while O drift stays live
%% beat: suitor
![QK-Clip rescales W_Q and W_K when max(S) > tau, leaving BF16 O rounding untouched](figures/d1_06_suitor_qkclip.png){right 55%}
- Rescales `W_Q, W_K` whenever head max score exceeds threshold
- Leaves BF16 `O` rounding error active every single step
- Qiu & Yao '25 internal FA patch hit frequent numerical issues
<!-- notes: 第二个方案是 Kimi K2 使用的 QK-Clip。图中虚线反馈环在监控到 max(S) 超过阈值 tau 后回缩 W_Q 和 W_K 的权重，但 FlashAttention 内部的 BF16 输出舍入误差依然每步注入，等于只压症状不治病根，而且需要维护阈值与最大值监控。作者也测试了 Qiu & Yao (2025) 修改 FA 内部的方案，但因频繁数值异常被排除出主表。 -->

# Villain: BF16 stored-O rounding injects bias into Q/K grads
%% beat: villain
![Fault chain from BF16 O store -> Delta D_i -> Delta dS_ij -> rank-1 Delta G_Q, Delta G_K -> Muon NS5](figures/d1_07_villain.png){full}
> Neither Muon alone nor task loss causes excess growth: ==BF16 stored-O rounding== feeds a persistent rank-1 bias into `NS5`
<!-- notes: 现在揭露结构性反派：为了将 HBM 读写减半，FlashAttention 把输出 O 存为 BF16（顶部灰色虚线框说明其合理初衷）。但由此产生的舍入误差 Delta O 会沿着红色链路逐步传导：先进入行内积偏差 Delta D_i = <dO_i, Delta O_i>，再变成得分梯度偏差 Delta dS_ij = -P_ij * Delta D_i，进而化作 W_Q 和 W_K 的低秩梯度偏差，最后送进 Muon 的 NS5。上方灰色旁路还标出 P 在 PV 中的次要舍入贡献。 -->

# Dilemma: keep fast BF16 FlashAttn or sacrifice loss and speed
%% beat: dark
![Two-horned dilemma: (a) keep BF16 FA-16 with logit drift vs (b) heavy Q/K caps or slow FP32 attention](figures/d1_08_dark_dilemma.png){full}
<!-- notes: 困境由此成型。看左侧面板 a，若保留高速 BF16 FlashAttention 且不做干预，O 的舍入偏差每步注入并让后期 logit 持续失控；看右侧面板 b，若为了控住 logit 而给 Q/K 加硬约束或退回全 FP32 注意力，则不得不付出验证损失劣化或算力吞吐骤降的代价。难道速度、精度和稳定性无法兼得？ -->

# Fact: top high-logit head puts ~90% mass on three tokens
%% beat: observation
![Horizontal bar chart of attention mass in representative RoPE head: period 40%, newline 32%, comma 17%, other 11%](figures/d1_chart_colselect.png){right 60%}
- Common-mode lift shifts min, mean, and max logits up together
- Vertical stripes lock onto frequent tokens across contexts
- Overlaps corpus token-frequency ranking (App. J.1)
<!-- notes: 在揭示核心洞察前，先看第 3.3 节刻画的异常头指纹。检查第 10,000 步最大 logit 的代表性 RoPE 头，最小、平均与最大 logit 同步抬升（共模抬升），且归一化注意力出现明显竖条纹：约 40% 质量落在句号 "."，32% 落在换行符 "\n"，17% 落在逗号 ","，三者合计接近 90%，其余所有 token 合计仅剩约 11%（衍生差值）。 -->

# Insight: rank-1 rounding drift aligns and gets amplified by Muon
%% beat: insight
![Comparison: FA16+Adam has weak left-vec alignment and oscillating sign vs FA16+Muon aligned rank-1 constant negative sign](figures/d1_09_insight.png){full}
> ==Rank-one output-rounding drift==: BF16 `O` errors share one aligned direction and negative sign, so `NS5` amplifies them coherently
<!-- notes: 核心洞察通过 Adam 与 Muon 的对照一目了然。看左侧 FA16+Adam：梯度误差的右奇异向量虽对齐均值输入 x_bar，但左奇异向量与均值方向 k_hat、q_hat 仅弱对齐，且动量投影符号反复在正负间震荡而相互抵消。再看右侧 FA16+Muon：左右奇异向量同时高度对齐，且动量平均符号持续为负；经过 NS5 谱归一化后，微小的秩一偏差被放大并相干累积，催生出共模抬升与竖条纹。 -->

# Three steps to localize, prove, and eliminate the drift
%% beat: challenges
- ❶ Isolate which FA intermediate dominates → ==O vs P Precision Ablation==
- ❷ Explain persistent accumulation & split → ==Rank-1 Outer Product + Thm 4.4==
- ❸ Cut drift without hurting Q/K capacity → ==Selective O16/O32 (+P32)==
<!-- notes: 有了这个洞察，整个诊断与修复自然拆解为三步：第一步，通过受控精度消融定位到底是 P 还是 O 主导误差；第二步，推导误差如何坍缩为同号秩一矩阵并证明两阶段分离；第三步，在不限制 Q/K 参数的前提下，仅对关键中间张量选择性升精度以切断漂移链路。 -->

# Overview: diagnosing and fixing Head H7 across three stages
%% beat: overview
![Overview: (1) Localize O vs P -> (2) Rank-1 Drift & Thm 4.4 -> (3) Selective O16/O32 (+P32) Kernel Fix](figures/d1_10_overview.png){full}
<!-- notes: 这张总览图把三个编号模块串成闭环。模块 1（黄色，徽章 1）通过配对 FP32 消融确认存储输出 O 的舍入误差 Delta O -> Delta D_i 为主因；模块 2（蓝色，徽章 2）揭示秩一结构与恒定负号如何被 NS5 放大，并用定理 4.4 刻画早期重合与后期分离；模块 3（绿色，徽章 3）在内核侧仅将 O 升至 FP16/FP32，并可选叠加 PV 处的 P32。 -->

# ❶ Which BF16 FlashAttention intermediate drives the spike?
%% beat: quest
![Quest 1: Candidate A (P in P*V) vs Candidate B (stored O) compared via paired Z_lo - Z_hi probe](figures/d1_11_q1_problem.png){full}
<!-- notes: 进入挑战一：在 Head H7 的 FlashAttention 反向中，究竟是哪一个低精度中间量引发了漂移？图中列出两个主要嫌疑：候选 A 是 P*V 乘法时舍入的注意力概率 P，候选 B 是前向写回 HBM 供反向读取的输出张量 O。作者采用配对差分探针 Z_lo - Z_hi，在完全相同的 Q、K、V、dO 状态下逐项升精度。 -->

# ❶ Controlled FP32 ablations isolate stored O as dominant
%% beat: mechanism
![Quest 1 step 1: P=FP32, O=BF16 leaves spike large](figures/d1_12_q1_mech_s1.png){full}
--
![Quest 1 step 2: P=BF16, O=FP32 removes most excess growth](figures/d1_12_q1_mech_s2.png){full}
--
![Quest 1 step 3: O=FP32 + P=FP32 matches FP32 reference](figures/d1_12_q1_mech_s3.png){full}
> Stored `O` is the primary source; `P` in `PV` adds a smaller secondary push
<!-- notes: 三步动画展示了受控消融的结果。第一步，只把概率 P 保持为 FP32 而 O 维持 BF16，红框所示的后期 logit 飙升几乎没有改善；第二步，反过来只把存储的 O 升至 FP32，大部分超额增长立刻消失（浅蓝框）；第三步，将 O 和 P 同时保持 FP32，整条轨迹几乎完全贴合全精度参考（绿色框）。 -->

# ❷ Why don't tiny Delta D_i errors cancel across five tokens?
%% beat: quest
![Quest 2 problem: five token cells x1..x5 emit Delta D_1..D_5 fanning into a sum instead of canceling](figures/d1_13_q2_problem.png){full}
<!-- notes: 进入挑战二：按直觉，五个 token（x1 "The" 到 x5 "cat"）各自产生的 BF16 舍入误差 Delta D_1 到 Delta D_5 既微小又随机，求和后理应像零均值噪声一样互相抵消。然而红色汇聚箭头显示，在送入 Muon NS5 之前，这些误差不仅没有归零，反而在上万步训练中持续累积出显著方向性偏移。 -->

# ❷ Outer products align on mean vectors, then NS5 amplifies
%% beat: mechanism
![Quest 2 step 1: outer-product sum expressions for Delta G_Q and Delta G_K](figures/d1_14_q2_mech_s1.png){full}
--
![Quest 2 step 2: stable rank drops toward 1 with negative momentum sign](figures/d1_14_q2_mech_s2.png){full}
--
![Quest 2 step 3: NS5 equalizes singular values into common-mode lift and vertical stripes](figures/d1_14_q2_mech_s3.png){full}
> After an early transient, stable rank approaches 1 with persistently negative `gamma_bar`
<!-- notes: 三步动画拆解了误差放大的完整数学链条。第一步（黄色），输出舍入通过 Delta D_i 展开为秩一外积之和，即 Delta G_Q = -tau sum Delta D_i k_bar_i x_i^T 与对应的 Delta G_K（NoPE 时 R_ij 取单位阵）。第二步（红色），经过早期瞬态后，误差矩阵的稳定秩逼近 1，左右方向锁定在均值向量上且动量平均符号持续为负。第三步（蓝色），Muon NS5 将奇异值拉平，把微小秩一偏差放大为全步长更新，推动共模抬升并聚焦 "."、"\n"、"," 三列。 -->

# ❷ Theorem 4.4 proves early overlap and late quadratic split
%% beat: mechanism
![Theorem 4.4 schematic: early overlap O(n) vs late split Theta(n^2) vs O(log n)](figures/d1_15_q2_theory.png){full}
> Relative logit gap grows at most linearly early, then explodes as `Omega(n^2 / log n)`
<!-- notes: 为严格证实这一机理，定理 4.4 在代表性检索模型（假设特征集中、任务对齐初始化及正交恒定秩一误差 chi > 0）下给出两阶段刻画。看左侧示意图：绿色早期区域内，高低精度轨迹几乎重合，相对差距至多随步数线性增长；进入红色后期区域后，高精度参考仅按 O(log n) 缓慢对数上升，而低精度偏差按 Theta(n^2) 二次方拉开，相对差距达 Omega(n^2 / log n)，同时两者的任务损失仍都收敛到最优值 L*。 -->

# ❸ Both all-BF16 and all-FP32 FlashAttn miss the sweet spot
%% beat: quest
![Quest 3 problem: All-BF16 FA-16 leaks Delta O vs All-FP32 FA-32 loses BF16 speed](figures/d1_16_q3_problem.png){full}
<!-- notes: 进入挑战三：如何设计内核级修复？目前两个极端都不理想。左侧全 BF16 FA-16 虽然最快，但 P 和 O 全是 BF16，持续漏出 Delta O 偏差；右侧全 FP32 FA-32 虽然干净，却把 Q、K、V 矩阵乘法也全升到了 FP32，白白丢掉 BF16 Tensor Core 吞吐。既然只有 O 和 P 致病，就没必要连累 Q、K、V。 -->

# ❸ Keep QKV BF16; promote only O (+P)
%% beat: mechanism
![Quest 3 step 1: keep Q, K, V BF16 matmuls intact](figures/d1_17_q3_mech_s1.png){full}
--
![Quest 3 step 2: promote O to FP16 (O16) or FP32 (O32) to cut primary error](figures/d1_17_q3_mech_s2.png){full}
--
![Quest 3 step 3: optionally keep P in FP32 for PV (O32+P32), matching Kimi K3](figures/d1_17_q3_mech_s3.png){full}
> `O16` saves memory when values stay in FP16 range; `O32` avoids overflow risk
<!-- notes: 三步动画展示选择性升精度方案。第一步（灰色），保持前向 Q、K、V 矩阵乘法全部留在高速 BF16。第二步（蓝色），仅把写回 HBM 供反向读取的 O 改为保存 FP16 副本（O16，低显存开销但需留意溢出范围）或 FP32 副本（O32，更稳妥），一举切断主误差 Delta D_i。第三步（绿色），进一步在 PV 乘法阶段将 P 保留在 FP32（O16+P32 或 O32+P32），抹除次级误差。这与 Kimi K3 大规模训练中将 O 保留为 FP32 的做法高度吻合。 -->

# Putting it together on Head H7: O32+P32 breaks the loop
%% beat: together
![Head H7 end-to-end with O32+P32: QKV stay BF16, FA fixes O and P in FP32, clean D_i enters Muon NS5](figures/d1_18_together.png){full}
<!-- notes: 把三个模块放回运行示例 Head H7 上审视完整数据流：tokens 经 untouched 的 BF16 W_Q、W_K、W_V 投影后进入改进后的 FlashAttention 内核（绿色徽章 3），其中 PV 概率和输出 O 都以 FP32 精度保留，使 Delta O 近似归零。随后传回 Muon NS5（蓝色徽章 2）的 D_i 与权重梯度不再携带同号秩一偏差，最终在不添加 QK-Norm 或 QK-Clip 的前提下维持稳定 logit 与完整表达能力。 -->

# Evaluation setup: 124M & 1B GPT-2 on FineWeb
%% beat: eval_setup
- **Models**: `124M` (5 seeds) & `1B` (App. J.2), RoPE & NoPE
- **Budget**: `10K` steps (`20K` RoPE FA-16); FineWeb
- **Questions**:
  - Q1: Do `O16/O32 (+P32)` cut `Logit_max` cleanly? (❶❸)
  - Q2: Trade-off vs `QK-Clip` and `QK-Norm`? (❷❸)
  - Q3: Gaps at frontier scale? (❸)
<!-- notes: 评测配置聚焦 124M（五种子均值与标准差）及 1B GPT-2 模型，在 FineWeb 上同时检验 RoPE 与 NoPE 两种位置编码，训练 10,000 步（RoPE FA-16 另延至 20,000 步验证不崩溃）。接下来重点对比选择性升精度与 QK-Clip、QK-Norm 在最大 logit 与验证损失上的帕累托权衡，并诚实列出尚未覆盖的边界。 -->

# ❶❷❸ O32+P32 cuts Logit_max 46.9x (RoPE) / 122x (NoPE)
%% beat: result
![Pareto scatter of Logit_max vs Val. loss on RoPE and NoPE from Tables 1 & 2, 5 seeds mean ± std](figures/d1_chart_mitigation.png){full}
> `O32+P32` hits best val loss on **both** RoPE (`3.3120`) and NoPE (`3.3667`), beating `QK-Norm` & `QK-Clip`
<!-- notes: 这张双面板帕累托散点图完整呈现主表 1 和表 2 的五种子实测数据（左下角越优）。左图 RoPE 下，Vanilla FA-16 落在右上角（46.7K, 3.3150），O32+P32 将 logit 降至 996（衍生约 46.9 倍降幅）并取得最低验证损失 3.3120；QK-Norm 虽压到 62 但损失升至 3.3251 且标准差达 0.0244（图中纵向误差棒已诚实标注截断）。右图 NoPE 下，全部四种内核方案都在两项指标上同时击败 Vanilla FA-16（156.7K）与 QK-Clip（4,024）。 -->

# Trade-offs, Kimi K3 alignment, and evaluation boundaries
%% beat: limits
- **Derived gap**: `QK-Norm` loses `+0.0131` (RoPE) / `+0.0158` (NoPE) nats
- **Industry link**: **Kimi K3** retains `O` in FP32
- **Not verified**: `FA-32`/`Math-16` rows, `1B` App. J.2 table, §5.3 cost
- **Scope gaps**: no MoE, FP8/FP4, >`1B`, downstream evals, or code
<!-- notes: 诚实梳理评测边界与工程权衡。从表 1、表 2 衍生计算，QK-Norm 相比 O32+P32 的验证损失分别高出 0.0131 和 0.0158 nats。实践上，论文明确指出 Kimi K3 在大规模训练中同样保留了 FP32 精度输出 O。同时需注意：本文检索到的 HTML 摘要截断了 1B 附录 J.2 的具体数值表与 §5.3 显存/耗时开销表，因此此处不作臆测；当前亦缺乏 FP8 注意力、MoE、>1B 规模及开源内核代码，且 O16 存在 FP16 溢出风险。 -->

# Summary
%% beat: summary
- **Pain → Culprit**: `FA-16` hits `46,720` (RoPE) / `156,672` (NoPE) from **stored-O rounding**
- **Insight**: ==Rank-1 output-rounding drift== aligns on mean dirs; `NS5` amplifies it
- **❶❷❸ O32+P32**: `996` / `3.3120` (RoPE, **~46.9×**) · `1,284` / `3.3667` (NoPE, **~122×**)
- Thanks! Questions? (code not released yet)
%% qr: https://arxiv.org/abs/2612.46356
<!-- notes: 总结全篇：Muon 后期注意力 logit 暴涨（RoPE 46,720、NoPE 156,672）并不等同于训练崩溃，也并非 Muon 单独所致，而是 BF16 FlashAttention 存储输出 O 的舍入误差产生同号秩一偏差并被 NS5 相干放大。通过将 O 升至 FP16/FP32 并可选叠加 P32，O32+P32 在 RoPE 和 NoPE 上分别把最大 logit 压低约 46.9 倍和 122 倍，同时取得最佳验证损失，且与 Kimi K3 的工业实践相互印证。 -->
