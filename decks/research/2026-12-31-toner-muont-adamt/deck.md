---
title: "Toner: Improving Muon and AdamW with Input Geometry"
subtitle: "Decoupled Inner/Outer Preconditioning & Async CUDA Side-Stream"
authors: "Mohamad Amin Mohamadi, Kaiyue Wen, Tianhao Wang, Zhiyuan Li*"
affiliations: "TTIC · Stanford University · UC San Diego"
venue: "arXiv:2612.47176 (Apache-2.0 Code)"
url: "github.com/mohamad-amin/Toner"
theme: light
font: FreeSans
accent: "#1F4E79"
problem: "#C00000"
good: "#2E7D32"
page_numbers: true
minutes: 15
---

<!-- story:
plot: P2 unnoticed fact + P1 indictment (standard optimizers ignore anisotropic layer inputs; coupled exponents underperform decoupled exponents)
mcguffin: "decoupled input-geometry preconditioning"
villain: isotropic matrix updates meet strongly anisotropic Transformer inputs (c_1 = 85-156x mean), so one leading axis absorbs median 21% of E[||dW x||^2]
bar: save pretraining tokens and updates at large batch sizes (4M-8M) with under 2% wall-clock overhead
pain: single leading input axis carries median 21% of E[||dW x||^2]; at 1.2B/8M batch, Muon reaches 2.9492 nats/tok
suitors: Vanilla Muon (dies: 2.9492 vs 2.9117 at 1.2B/8M), Equal-exponent MuonT (1/4,1/4) (dies: loses 16/16 Marin runs to (1/2,1/8) by 6.4-9.0 mnats at 1.2B), KL-SOAP/Shampoo (dies: beaten by MuonT at 512K/1M/2M FineWeb batches)
dark: strong symmetric a=b=1/2 over-damps dominant signals, while weak a=b=0 leaves 21% energy stuck on e_1 -> impossible?
turn: inner H_a (before NS) reorients updates while outer R_b (after NS) rescales output energy as c_i^(1-2b); b=1/8 drops e_1 median share from 21% to 7.9% (Sec. 2.2, 3.2)
tags: ❶ Track online C_t cheaply  ❷ Decouple inner H vs outer R  ❸ Overlap async CUDA side-stream
release: 1.2B/8M drops 2.9492 -> 2.9117 nats/tok (est. 22.5% token saving); 1.2B/4M saves est. 13.0% for +1.8% total time and +10.5% HBM (8x H200)
url: https://github.com/mohamad-amin/Toner
-->

# Transformer inputs are severely anisotropic, yet optimizers ignore it
%% beat: hook
![Anisotropic input ellipse e_1 huge vs e_2..e_512 tiny feeding standard Muon/AdamW](figures/d2_01_hook.png){right 55%}
- Hidden-layer inputs spike along a handful of directions
- `Muon` and `AdamW` normalize gradients, not input covariance
- !!Isotropic steps!! collide with skewed `C = E[x x^T]`
<!-- notes: 先看核心动机。Transformer 线性层的输入向量并非各向同性：如图中扁平椭圆所示，极少数主方向 e_1 的幅值远大于其余 e_2 到 e_512。然而，无论 Muon 还是 AdamW，都只针对梯度本身做正交化或逐元素缩放，完全忽视了输入二阶矩 C = E[x x^T] 的强各向异性几何结构。 -->

# One input direction absorbs median 21% of output-change energy
%% beat: stakes
%% big: 21%
%% sub: median share of E[||dW x||^2] from ONE leading direction e_1 (c_1 = 85-156x layer mean tr(C)/d_in)
%% source: 32 attention layers, Muon-trained Marin 130M, 2.68B tokens (arXiv:2612.47176v1, Sec. 2.2)
<!-- notes: 看 Marin 130M 在 2.68B token 上的实测剖析：跨 32 个注意力层，最大特征值 c_1 是层均值 tr(C)/d_in 的 85 到 156 倍；约 80% 的特征值低于均值，仅 37 个方向（共 512 维）就占去一半能量。更关键的是，单个主方向 e_1 就吃掉了输出变化能量 E[||dW x||^2] 的中位数 21%，导致其余长尾方向长期推进缓慢。 -->

# Running example: Llama block with four shared input pools
%% beat: background
![Running example: Llama ProjectionBlock with C_qkv, C_o, C_gu, C_down and spectrum e_1..e_512](figures/d2_02_bg_toy.png){full}
<!-- notes: 这是贯穿本报告的运行示例：Llama 风格 Transformer 块（对应仓库中的 ProjectionBlock 适配器，d_in=512）。左侧把 7 个隐藏线性层归并为 4 组共享输入统计池：q、k、v 共用 C_qkv，gate 与 up 共用 C_gu，o 和 down 各用 C_o 与 C_down（嵌入、LM head 和归一化层仍交由 AdamW）。右侧展示 C_qkv 的特征谱：红色 e_1 高耸，橙色 e_2..e_37 占去半数能量，蓝色长尾 e_38..e_512 极为平坦。 -->

# Coordinate reparameterization leaves the forward pass unchanged
%% beat: background
![Reparameterization y = W x = W~ (R x) with W = W~ R maps updates back via dW = dW~ R](figures/d2_03_bg_coord.png){full}
<!-- notes: Toner 的数学出发点非常优雅：对任意线性层做可逆坐标变换 W = W~ R，其中 R 正比于 C^(-alpha)。前向计算 y = W~ (R x) 严格等价于原始 y = W x，因此完全不改动前向网络和推理部署；但在新坐标下输入 R x 条件数大幅改善。在新坐标执行一步 Muon 或 AdamW 后，再通过 dW = dW~ R 映射回原权重，等价于 C 加权谱范数下的最速下降。 -->

# Suitor 1: Vanilla Muon leaves e_1 dominating large-batch steps
%% beat: suitor
![Vanilla Muon (a=0, b=0): isotropic update hits skewed x so e_1 hogs output change](figures/d2_04_suitor_muon.png){right 55%}
- Orthogonalizes `M_t` in raw coordinates (`a=0, b=0`)
- Single axis `e_1` absorbs median `21%` of `E[||dW x||^2]`
- At `1.2B / 8M` batch: `2.9492` vs `2.9117` nats/tok
<!-- notes: 第一位候选者就是原生 Muon（即 a=0, b=0）。如图，NS(M_t) 在原始权重空间做出各向同性的正交更新，但乘上极度偏斜的输入 x 后，输出变化能量仍被 e_1 独占（中位 21%），其余 e_2 到 e_512 长尾方向严重吃不饱。在 Marin 1.2B / 8M 大批量下，Muon 最终验证损失停在 2.9492，明显落后于 MuonT 的 2.9117。 -->

# Suitor 2: Equal-exponent MuonT (1/4, 1/4) couples two jobs
%% beat: suitor
![Equal-exponent MuonT (1/4, 1/4) forces a = b, losing to (1/2, 1/8) across all 16 Marin runs](figures/d2_05_suitor_equal.png){right 55%}
- Coordinate math yields symmetric `polar(M R) R`
- Forcing `a = b = 1/4` under-rotates inside & over-scales outside
- !!Loses 16/16!! Marin runs vs `(1/2, 1/8)` (`6.4-9.0` mnats at `1.2B`)
<!-- notes: 第二位候选者是直接套用坐标推导得到的等指数 MuonT (1/4, 1/4)。如图中虚线所示，它强行令正交化前的内部因子 H 与正交化后的外部因子 R 取相同指数 1/4。这导致内部旋转偏弱、外部缩放又偏猛。在全部 16 组 Marin 模型与批量对比中，等指数方案无一例外输给了解耦的 (1/2, 1/8)（在 1.2B 上落后 6.4 到 9.0 millinats）。 -->

# Suitor 3: Two-sided Shampoo / KL-SOAP carry extra L factor
%% beat: suitor
![Shampoo/KL-SOAP store both L (d_out x d_out) and R (d_in x d_in) vs Toner input-only shared C_t](figures/d2_06_suitor_soap.png){right 55%}
- Two-sided preconditioners track both `L` and `R` matrices
- `KL-SOAP` wins at `128K` on modded-nanoGPT FineWeb (`162M`)
- **MuonT** beats all 5 baselines at `512K`, `1M`, and `2M`
<!-- notes: 第三类方案是 Shampoo、KL-SOAP 等双侧二阶优化器。看图上方，它们同时维护输出侧矩阵 L（d_out × d_out）与输入侧矩阵 R（d_in × d_in）；而图下方的 Toner 去掉了 L 因子，只针对共享的输入二阶矩 C_t 建模。在 162M modded-nanoGPT FineWeb 基准上，KL-SOAP 仅在 128K 小批量胜出，进入 512K、1M、2M 更大批量后，MuonT 击败全部 5 个调优基线。 -->

# Villain: Muon balances gradient singular values, not inputs
%% beat: villain
![Villain diagram: isotropic update ball times skewed input ellipse yields mismatched output step](figures/d2_07_villain.png){full}
> Neither Newton-Schulz nor batch scaling is broken: ==input anisotropy== skews every isotropic update onto `e_1`
<!-- notes: 现在揭露结构性反派：并不是 Newton-Schulz 正交化失效，也不是大批量本身必然退化，而是“各向同性的矩阵更新”撞上了“强各向异性的层输入”。左侧蓝色圆球代表 Muon 在各输入轴上均匀分配步长；中间黄色扁椭圆代表输入能量高度集中在 e_1；二者相乘后（右侧红框），绝大部分输出更新被迫倾倒在 e_1 上，长尾方向 e_38 到 e_512 被严重忽视。 -->

# Dilemma: equal exponents either starve tail or amplify noise
%% beat: dark
![Two-horned dilemma: (a) symmetric weak leaves e_1 dominant vs (b) symmetric strong over-damps dominant signals](figures/d2_08_dark_dilemma.png){full}
<!-- notes: 等指数坐标变换把我们逼进两难困境。左图面板 a：若取较弱的对称指数（a=b=0 或 1/4），内部旋转 H 不够强，e_1 依然统治梯度方向，长尾轴学不动；右图面板 b：若把对称指数拉高到 a=b=1/2，外部因子 R_(1/2) 过度压制主方向并放大噪声特征方向。难道只有一颗旋钮可调？ -->

# Fact: 37/512 axes hold 50%; b=1/8 cuts e_1 to 7.9%
%% beat: observation
![Marin 130M input spectrum: 37/512 dirs hold 50% of tr(C), and b=1/8 cuts e_1 median output share from 21.0% to 7.9%](figures/d2_chart_anisotropy.png){full}
<!-- notes: 第 2.2 节与 3.2 节的实测统计指明了破局点。左图展示 Marin 130M 32 个注意力层的特征谱偏斜：仅 37 个主方向（占 d_in 的 7.2%）就持有 tr(C) 的一半能量，约 80% 特征值位于均值以下，最大特征值 c_1 是均值的 85 到 156 倍。右图展示引入外部指数 b=1/8 的效果：单方向 e_1 对输出变化的贡献中位数从 21.0% 骤降至 7.9%（衍生降幅 62.4%）。 -->

# Insight: decouple inner reorientation H from outer scaling R
%% beat: insight
![Before: equal-exponent polar(M R_a) R_a vs Ours: decoupled H_(1/2) reorients before NS, R_(1/8) rescales after NS](figures/d2_09_insight.png){full}
> ==Decoupled input-geometry preconditioning==: strong inner `H_(1/2)` rotates updates; mild outer `R_(1/8)` balances output energy
<!-- notes: 核心洞察打破了“内外必须同指数”的思维定式。左图理论推导把同一因子 R_a 塞在 polar 两侧，迫使一颗旋钮同时干两件活；右图 MuonT 果断解耦为两个独立角色——正交化前的内部因子 H_(1/2)（蓝框）专门把动量重新定向到弱特征方向；正交化后的外部因子 R_(1/8)（绿框）专门按 c_i^(1-2b) 温和缩放各方向输出变化，并搭配外部形状权重衰减。 -->

# Three engineering challenges to make Toner fast and stable
%% beat: challenges
- ❶ Capture `C_t` cheaply without HBM blow-up → ==Chunked Gram & Trace Ridge==
- ❷ Align regularization with outer `R_b` & AdamW → ==Decoupled Rule & Shaped WD==
- ❸ Hide eigendecomp latency in step time → ==Async CUDA Side-Stream==
<!-- notes: 思路清晰之后，落地到 1.2B 规模并控制在不到 2% 的额外时间开销内，还需要跨过三道工程难关：挑战一，如何用极小显存和稳定尺度在线估计每层 C_t；挑战二，如何让权重衰减与外部因子 R_b 协调并推广到 AdamW；挑战三，如何把矩阵特征分解和求逆幂从关键路径上彻底隐藏起来。 -->

# Overview: Toner wraps standard Muon and AdamW with three parts
%% beat: overview
![Overview: (1) Online Chunked Gram & EMA C_t -> (2) Decoupled NS(M H) R + Shaped WD -> (3) Async CUDA Side-Stream](figures/d2_10_overview.png){full}
<!-- notes: 这是 Toner 的系统总览。模块 1（黄色，徽章 1）通过分块 Gram 矩阵与迹归一化在线更新共享输入池 C_t 和阻尼矩阵 A_t；模块 2（蓝色，徽章 2）执行解耦的 NS(M_t H_(1/2)) R_(1/8) 更新及外部塑造权重衰减，不改动标准 Newton-Schulz 内核；模块 3（绿色，徽章 3）利用异步 CUDA 副流将统计与因子求根完全重叠在最后一个微批的反向传播背后。 -->

# ❶ Naive activation capture bloats HBM and drifts ridge scale
%% beat: quest
![Quest 1 problem: buffering all microbatch rows blows up HBM; raw C_t scale breaks fixed ridge eps](figures/d2_11_q1_problem.png){full}
<!-- notes: 先看挑战一的陷阱。如果为了算精确的输入二阶矩而把所有微批的采样激活行全部缓存在显存里，在 1.2B、4M 批量下仅缓冲就要吃掉每卡 23.46 GiB 显存！另一方面，如果直接对未归一化的原始 C_t 加固定阻尼 eps，由于不同层和不同训练阶段的激活幅值差异巨大，逆幂 H = C^(-a) 会变得极不稳定。 -->

# ❶ Chunked Gram + trace-normalized EMA shrinks buffer 16x
%% beat: mechanism
![Quest 1 step 1: chunked Gram accumulation X^T X / k_t across 4 shared pools](figures/d2_12_q1_mech_s1.png){full}
--
![Quest 1 step 2: online EMA C_t with rho=0.938 (Marin) or 0.95 (nanoGPT)](figures/d2_12_q1_mech_s2.png){full}
--
![Quest 1 step 3: trace-normalized A_t = d_in C_t / tr(C_t) + eps I yields H_a and R_b](figures/d2_12_q1_mech_s3.png){full}
> Chunked Gram cuts sampled-row buffer from `23.46` to `1.47 GiB/GPU` (derived `-93.7%`)
<!-- notes: 三步动画展示挑战一的解法。第一步（黄色），不再缓存全部激活行，而是将微批输入切片分块累加 X^T X / k_t 到 4 个共享池（qkv、o、gate/up、down），实测把缓冲从 23.46 GiB/GPU 压到 1.47 GiB/GPU。第二步（蓝色），用指数滑动平均更新 C_t（Marin 取 rho=0.938，nanoGPT 取 0.95）。第三步（绿色），做迹归一化得到均值为 1 的 A_t = d_in C_t / tr(C_t) + 0.001 I，再构造稳定的逆幂因子 H_a 与 Frobenius 归一化的 R_b。 -->

# ❷ Plain weight decay fights the outer factor R_b
%% beat: quest
![Quest 2 problem: plain WD -eta lambda W fights R_b vs shaped WD -eta lambda W R_b^2](figures/d2_13_q2_problem.png){full}
<!-- notes: 进入挑战二：如果直接把普通权重衰减 -eta*lambda*W 套在解耦更新外面，由于衰减在所有输入轴上力度均匀，就会与外部因子 R_b 的缩放方向产生冲突，削弱外缩放带来的大批量收益。正确的做法是在变换坐标 W~ 中对原权重罚项 0.5||W~ R_b||_F^2 求导再映射回来，得到右图的外部塑造权重衰减 -eta*lambda*W*R_b^2。 -->

# ❷ MuonT splits rotation, scaling, and shaped decay cleanly
%% beat: mechanism
![Quest 2 step 1: inner H_(1/2) reorients momentum M_t before NS](figures/d2_14_q2_mech_s1.png){full}
--
![Quest 2 step 2: outer R_(1/8) rescales orthogonalized update energy as c_i^(1-2b)](figures/d2_14_q2_mech_s2.png){full}
--
![Quest 2 step 3: final MuonT update with shaped WD and 2 sqrt(2) LR scaling](figures/d2_14_q2_mech_s3.png){full}
> Shaped weight decay improves outer scaling across **all four** tested batch sizes (Sec. 5.2)
<!-- notes: 三步动画完整呈现默认 MuonT (1/2, 1/8) 的更新规则。第一步（蓝色），正交化前用强内部因子 H_(1/2) 右乘动量 M_t，把梯度旋转向长尾方向 e_38..e_512。第二步（黄色），送入标准 Newton-Schulz 正交化后右乘温和的外部因子 R_(1/8)，按 c_i^(1-2b) 重新平衡各方向输出变化。第三步（绿色），执行权重更新并附加塑造权重衰减 -eta*lambda*W*R_(1/8)^2，学习率相对 Muon 按 2*sqrt(2) 倍缩放而权重衰减 lambda 保持不变。 -->

# ❷ AdamT applies matched (1/4, 1/4) with norm preservation
%% beat: mechanism
![AdamT architecture: m_t in original coords, v_t from transformed grads, Frobenius-norm preservation + shaped WD](figures/d2_15_q2_adamt.png){full}
> `AdamT` beats `AdamW` in **8/8** Marin runs (`130M-520M`) and **4/4** nanoGPT batches (`23.1-80.8` mnats)
<!-- notes: 同一套坐标变换思想也无缝推广到 AdamW，即 AdamT。它采用等指数 (1/4, 1/4)：一阶动量 m_t 保留在原始坐标（灰色框），二阶矩 v_t 由变换后梯度累积（蓝色框）；映射回原空间后显式归一化以保持自适应更新的 Frobenius 范数，并同样配合塑造权重衰减（绿色框）。实测在 8 组 Marin 和 4 组 modded-nanoGPT 对比中全部击败 AdamW。 -->

# ❸ Synchronous eigendecomposition stalls the main stream
%% beat: quest
![Quest 3 problem: running Gram, NCCL pool, and eigh synchronously creates an exposed stall before opt step](figures/d2_16_q3_problem.png){full}
<!-- notes: 来看挑战三的性能瓶颈。如果像参考 PyTorch 实现那样在主 CUDA 流上每一步同步执行 Gram 汇总、NCCL 全局归约和完整特征分解 eigh()，红色斜线阴影所示的耗时就会完全暴露在反向结束和优化器更新之间的关键路径上，吞掉宝贵的 Token 节省红利。 -->

# ❸ Async CUDA side-stream overlaps Gram & roots with backward
%% beat: mechanism
![Quest 3 step 1: forward hooks capture BF16 inputs excluding activation recompute](figures/d2_17_q3_mech_s1.png){full}
--
![Quest 3 step 2: begin() runs side-stream Gram, NCCL pooling, and eigenbasis-reuse root refinement](figures/d2_17_q3_mech_s2.png){full}
--
![Quest 3 step 3: 10-iter BF16-in/FP32-out NS runs using current-step stats, not lagged roots](figures/d2_17_q3_mech_s3.png){full}
> `FastMuonT` reuses a recent eigenbasis while refreshing factors from **current-step** `C_t`
<!-- notes: 开源仓库提供的 FastMuonT 用三步把开销压进 2% 以内。第一步（黄色），前向钩子在 BF16 前向时捕获并分块累加输入统计（在重计算前停止捕获避免双计）。第二步（蓝色），在最后一个微批反向前调用 begin()，将 Gram 归约、NCCL 汇总与因子求根推到副 CUDA 流并行计算；它复用近期特征基做快速精炼，必要时自动回退精确 eigh。第三步（绿色），优化器基于当步最新统计（而非陈旧滞后根）执行默认 10 次 BF16 输入/FP32 输出的 NS 迭代。 -->

# Putting it together: one FastMuonT step timeline on Rank 0
%% beat: together
![Rank 0 timeline: Main stream Fwd hooks -> Final uB Bwd -> NS(M H) R + WD, overlapped with Side stream Pool C_t + Roots](figures/d2_18_together.png){full}
<!-- notes: 把全部三个模块拼到 Rank 0 的单步时间轴上：上方主 CUDA 流先完成前向与分块钩子捕获（徽章 1），随后进入最终微批反向传播并同步 DDP 梯度；与此同时，下方绿色副流（徽章 3）并行执行输入统计汇集与特征基精炼，并在优化器 step() 前准时就绪。最后主流行云流水地跑完解耦更新 NS(M H_(1/2)) R_(1/8) 与塑造权重衰减（徽章 2）。 -->

# Evaluation setup: Marin (up to 1.2B) & modded-nanoGPT
%% beat: eval_setup
- **Marin** (C4 Paloma): `130M–1.2B` non-emb (`2.68B–24.16B` tok)
- **nanoGPT** (FineWeb): `162M`, `1.70B` tok vs 5 baselines
- **Questions**:
  - Q1: Large-batch (`4M–8M`) token savings? (❶❷)
  - Q2: `8x` overtraining & fewer updates? (❷)
  - Q3: `8x H200` runtime & HBM cost? (❸)
<!-- notes: 评测涵盖两大主流预训练基准：一是 Marin 的 Llama 架构序列（非嵌入参数 1.3 亿至 12 亿，约 20 token/参数，在 C4 Paloma 上评估验证损失）；二是 1.62 亿参数的 modded-nanoGPT FineWeb 基准，正面硬刚 5 个精细调优的优化器基线。此外还在 8×H200 单节点上实测了 1.2B/4M 的完整墙钟与显存开销。 -->

# ❶❷ Saves est. 22.5% tokens at 1.2B/8M and halves updates at 4M
%% beat: result
![Marin 1.2B C4 val loss (zoomed y-axis) and estimated token saving ranges across budgets](figures/d2_chart_marin.png){full}
> Wins **14/16** runs vs `Muon` and **16/16** vs `(1/4,1/4)`; `130M` beats `Muon` in **3,413 vs 5,120** updates (`1/3` fewer)
<!-- notes: 左图展示 Marin 1.2B（24.16B token）的关键验证损失（注意纵轴已缩放标注）：8M 批量下 MuonT 把 C4 损失从 2.9492 降到 2.9117（降 37.5 millinats），对应估计节省 22.5% token（敏感性区间 20.1%–26.4%）；更惊喜的是 4M 批量的 MuonT（2.8936）用一半更新步数就击败了 2M 批量的 Muon（2.8986）。右图汇总各区间估计节省量：全部 4 个模型 4M 批量节省 13%–24%，130M 8 倍过训练（21.47B token）仍维持 10%–13%。 -->

# ❸ Overhead: +1.8% total time and +10.5% peak HBM on 8x H200
%% beat: overhead
![Table 1 runtime, step time, peak HBM, and chunked row-buffer overhead on 8x H200 (Marin 1.2B, 4M batch)](figures/d2_chart_overhead.png){full}
> `430,899 → 425,942 tok/s` (`-1.2%`) — small vs est. **13.0%** token saving (`2.9090` control)
<!-- notes: 来看表 1 的诚实系统开销（8×H200，Marin 1.2B，4M 批量，5,760 步 / 24.16B token）：总训练时间从 15 小时 53 分增至 16 小时 10 分（+1.8%，多 17 分钟），中位单步耗时从 9.734 秒到 9.847 秒（+1.2%），中位吞吐下降 1.2%，峰值显存从 62.45 GiB 升至 69.02 GiB（+10.5%）；而分块 Gram 把采样行缓冲从 23.46 GiB 砍到 1.47 GiB/GPU。相比独立 Muon 对照组（2.9090）估算的 13.0% token 节省，代价相当划算。 -->

# Engineering constraints and unverified evaluation boundaries
%% beat: limits
- **Scope**: max `1.2B` dense, no `MoE`, val loss only, single large seed
- **Caveats**: `8M` extrapolated (App. C); timed runs differ in revision; App. `A.3` truncated
- **Fast backend**: FP32 masters + BF16 acts, widths ÷ `256`, **DDP only** (no FSDP)
<!-- notes: 最后诚实列出工程约束与尚未验证的边界。论文层面：实验最大停在 1.2B 稠密模型，不含 MoE 与下游任务评测，大运行为单种子，且 8M token 节省率由小批量幂律曲线外推，表 1 两组计时运行于不同日期与代码版本；此外本次检索到的 HTML 截断了附录 A.3 的 AdamT 具体数值表。工程层面：当前 Apache-2.0 的 Fast CUDA 后端仅支持 DDP 副本参数（尚不支持 FSDP/ZeRO、TP/PP），要求 FP32 主权重、BF16 激活与 256 整除的统一块宽度。 -->

# Summary
%% beat: summary
- **Insight**: `e_1` takes **21%** of output change; ==decouple H_(1/2) & R_(1/8)== (`→ 7.9%`)
- **Results**: `14/16` vs `Muon` · `1.2B/8M` **-37.5 mnats** (est. **22.5%** tok) · **8/8** `AdamT`
- **❶❷❸ System**: **+1.8%** time, **+10.5%** HBM (`8×H200`); buffer `23.46→1.47 GiB`
- Thanks! Code: `github.com/mohamad-amin/Toner`
%% qr: https://github.com/mohamad-amin/Toner
<!-- notes: 总结全篇：Transformer 层输入的强各向异性导致单个主方向吞掉中位 21% 的输出变化能量。Toner 通过将正交化前的内部旋转 H_(1/2) 与正交化后的外部缩放 R_(1/8) 解耦并配合塑造权重衰减，在 1.2B/8M 批量下将 C4 损失降低 37.5 millinats（估计节省 22.5% token），且 130M 上以少 1/3 更新步数击败 Muon。配合分块 Gram 与异步 CUDA 副流，8×H200 墙钟开销仅 +1.8%，Apache-2.0 代码已开源。 -->
