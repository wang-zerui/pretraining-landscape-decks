---
title: "BFPS: Bidirectional Folded Prefix Scan CP for Linear Attention"
subtitle: "Log-depth, constant-memory context parallelism under zigzag partitioning"
authors: "Ruiyu Qiu, Weiqiang Wu*, Peng Guo, Zhi Li, Jiangben Wang"
affiliations: "Huawei Technologies Co. Ltd. (Ascend / FSDPTurbo stack)"
venue: "arXiv:2612.46190v1 (cs.AI, 29 Dec 2026)"
url: "arxiv.org/abs/2612.46190"
theme: light
font: FreeSans
accent: "#1F4E79"
problem: "#C00000"
good: "#2E7D32"
page_numbers: true
minutes: 15
---

<!-- story:
plot: P4 old dream new substrate (+ P2 unnoticed fact of zigzag neighbor pairing)
mcguffin: "folded dual-domain prefix scan"
villain: non-contiguous zigzag chunk pairs with non-commutative non-invertible affine transitions
bar: sub-linear communication depth AND O(D) temp memory while preserving zigzag causal balance and exact KDA/GDN semantics
pain: 4.75x slower KDA vs LASP, 2.36x slower and >12 GB temp memory vs KCP at 256 Ascend 950DT NPUs
suitors: LASP (dies: O(P) serial rounds, 4.75x slower), LASP-2 & ZeCO (dies: diagonal-only, cannot run KDA/GDN), KCP / FLA-CP (dies: O(PD) AllGather, >12 GB temp mem, 2.36x slower)
dark: serial chains scale depth as O(P); AllGather scales memory as O(PD) (>12 GB/rank); diagonal shortcuts break KDA
turn: adjacent zigzag ranks (2k, 2k+1) ALREADY hold logically adjacent chunks (C_2k, C_2k+1) and (C_2j, C_2j+1) — one summary swap folds both halves into disjoint odd/even domains (Eq. 4, Table 1)
tags: ❶ Fold adjacent pairs into contiguous intervals  ❷ Scan odd & even halves in parallel  ❸ Distribute prefixes & overlap head groups
release: 4.75x KDA vs LASP, 2.36x vs KCP, 2.85x/1.50x 1B hybrid throughput, -98.9% temp memory (~140 MB flat) on 256 Ascend 950DT NPUs
url: https://arxiv.org/abs/2612.46190
-->

# Hybrid models mix linear and full attention layers
%% beat: hook
![Hybrid long-context stack interleaves 3 KDA linear-attention layers with 1 MLA full-attention layer on shared zigzag CP](figures/bfps_01_hook.png){right 55%}
- Long-context LLMs mix **KDA/GDN** with **MLA**
- **Zigzag CP** balances causal full-attention pairs
- Linear layers must share that same layout
<!-- notes: 现代长上下文大模型越来越多采用线性注意力与全注意力混合架构，例如本文评估的 1B 混合模型每三层 KDA 配一层 MLA。由于全注意力在因果掩码下存在负载不均，混合训练普遍采用之字形（zigzag）上下文并行分区，把靠前和靠后的序列块配对到同一设备。因此线性注意力层也必须直接工作在这种非连续的 zigzag 布局上，而不能随意重排整条 token 序列。 -->

# Zigzag CP makes KDA slow or memory-hungry
%% beat: stakes
%% big: 2.36x - 4.75x
%% sub: slower KDA operator (vs BFPS) on 256 Ascend 950DT NPUs — and KCP buffers >12 GB/rank
%% source: arXiv:2612.46190v1 (Sec 4.1-4.2, 16K tokens/NPU, 256 Ascend 950DT NPUs; LASP 4.75x, KCP 2.36x slower)
<!-- notes: 一旦把 KDA 放到 256 卡 Ascend 950DT 上跑 16K token/卡 的 zigzag CP，现有方案就会撞墙：串行传递状态的 LASP 慢了 4.75 倍；用 AllGather 收集全局摘要的 KCP 不仅慢了 2.36 倍，而且每张卡还要额外占用超过 12 GB 的临时扫描缓冲区。对于长序列多卡训练而言，这种通信深度和显存爆炸都无法接受。 -->

# Running example: four ranks hold eight zigzag chunks
%% beat: background
![Running example: logical chunks C0..C7 split across even ranks R0/R2 and odd ranks R1/R3 in zigzag pairs](figures/bfps_02_bg_toy.png){full}
<!-- notes: 下面整场报告我们都固定使用这个 P=4、共 8 个块（C0 到 C7）的运行示例。上方是逻辑顺序：前半段 C0 到 C3 用蓝色表示，后半段 C4 到 C7 用橙色表示。下方是物理布局：偶数卡 R0 拿 (C0, C7)，奇数卡 R1 拿 (C1, C6)，R2 拿 (C2, C5)，R3 拿 (C3, C4)。这样每张卡的因果计算量平衡了，但同一张卡里的两块在逻辑上并不相邻，中间隔着红色标注的断层。 -->

# Affine summaries turn chunks into associative steps
%% beat: background
![Each chunk produces affine summary T_i=(M_i,B_i) of size D; composition is associative but non-commutative](figures/bfps_03_bg_affine.png){full}
<!-- notes: 在 KDA 和 GDN 这类非对角转移线性注意力里，每个分块 C_i 在不知道前序状态 S_i^in 的情况下，也能先本地算出仿射摘要 T_i=(M_[i], B_[i])，大小是每头 D = d_k^2 + d_k d_v。右侧展示了两块摘要的复合算子：它满足结合律，所以可以做并行前缀扫描；但不满足交换律也不可逆，所有复合都必须严格保持逻辑先后顺序。 -->

# LASP chains every chunk through serial P2P hops
%% beat: suitor
![LASP passes boundary state serially from C0 to C7 across R0..R3 forming a 2P-1 dependent chain](figures/bfps_04_suitor_lasp.png){full}
> Verdict: O(D) memory, but O(P) serial hops — **4.75x slower** at 256 NPUs
<!-- notes: 先看第一个已有方案 LASP。回到我们的四卡示例，它沿着逻辑顺序 C0 -> C1 -> C2 -> C3 -> C4 -> C5 -> C6 -> C7 依次通过点对点通信传递边界状态。红色箭头表明在 zigzag 布局下数据需要在卡间来回折返，形成长度为 2P-1 的严格串行依赖链。虽然临时显存只有 O(D)，但 256 卡下通信深度线性爆炸，导致 KDA 算子比 BFPS 慢 4.75 倍。 -->

# ZeCO and LASP-2 break under non-diagonal coupling
%% beat: suitor
![Diagonal decay matrix in GLA has independent rows whereas KDA/GDN transition matrix couples all rows](figures/bfps_05_suitor_zeco.png){full}
> Verdict: O(D) pipelining relies on diagonal decay — **cannot run KDA/GDN**
<!-- notes: 第二类方案是 ZeCO 和 LASP-2。左侧展示了 GLA 这种对角衰减模型：矩阵只有绿色对角线非零，各行互不耦合，所以 ZeCO 能按 key 维度做行级流水 All-Scan，LASP-2 能直接把贡献相加。但右侧的 KDA 和 GDN 包含 delta 规则项，转移矩阵满阵耦合了所有行，因此按行切分或直接相加都会出错，这两类方法无法直接用于 KDA。 -->

# KCP gathers every summary onto every single rank
%% beat: suitor
![KCP and FLA-CP AllGather all 2P summaries to every rank requiring O(PD) wire and temporary buffer](figures/bfps_06_suitor_kcp.png){full}
> Verdict: O(1) collective round, but **O(PD) memory (>12 GB)** and **2.36x slower**
<!-- notes: 第三个方案是 KCP 以及 FLA-CP。它支持非对角转移和 zigzag 分区，做法非常直接：中间红色总线把所有 2P 个本地摘要 AllGather 到每张卡上，然后各自在本地按逻辑顺序重排扫描。这样虽然只有一轮集合通信，但每张卡底部都堆叠了一个斜线阴影的 O(PD) 缓冲区。到 256 卡时每卡要存超过 12 GB 临时数据，通信量和显存双双失控，慢了 2.36 倍。 -->

# Non-contiguous pairs prevent local summary merging
%% beat: villain
![Structural villain: non-contiguous zigzag pair requires two prefixes under non-commutative composition](figures/bfps_07_villain.png){full}
<!-- notes: 把三个失败案例连起来看，真正的结构性病根并不是某个基线实现差，而是三个约束同时咬合：第一，zigzag 让每张卡的 C_r 和 C_{2P-1-r} 逻辑不连续；第二，每张卡需要 H_r 和 H_{2P-1-r} 两个完全不同的前缀；第三，非对角仿射复合既不能交换也不能求逆。直接套用标准并行前缀扫描，每张卡每轮都得维护两套状态、发两条消息。 -->

# Prior methods hit a depth, memory, or exactness wall
%% beat: dark
![Context-parallelism trilemma: serial P2P fails depth, AllGather fails memory/wire, diagonal shortcuts fail exactness](figures/bfps_08_dark.png){full}
<!-- notes: 于是我们陷入了一个看似无解的三难困境：左边的 LASP 保住了 O(D) 显存，却死在 O(P) 深度；中间的 KCP 保住了 O(1) 轮次，却死在 O(PD) 显存和通信量；右边的 ZeCO 与 LASP-2 牺牲了非对角精确性，根本跑不了 KDA。难道在 zigzag 布局下，我们就不能同时拿到亚线性通信深度、常数级临时显存和严格精确的 KDA 语义吗？ -->

# Asymptotic map reveals an empty log-P / O(D) corner
%% beat: observation
![Asymptotic complexity comparison at P=256: BFPS occupies the log2(P)+1 rounds and O(D) memory corner](figures/bfps_chart_01_complexity.png){full}
%% caption: Asymptotic scaling from Table 1 (arXiv:2612.46190); P=256 gives log2(P)+1 = 9 rounds for BFPS
<!-- notes: 把 Table 1 的复杂度在 P=256 处画成二维图，就能一眼看到空白角落：右下角是串行派 LASP 和 ZeCO（256 轮、O(D) 显存），左上角是全收集派 KCP 和 LASP-2（1 轮、256D 显存）。左下角的绿色区域——对数级轮次、同时保持 O(D) 显存——之前是空的。对于 P=256，log2(P)+1 只需要 9 轮点对点通信。 -->

# Adjacent zigzag ranks already hold neighboring chunks
%% beat: insight
![Before/after: R0 (C0,C7) and R1 (C1,C6) swap T0 and T6 to form contiguous intervals E_3 and G_0](figures/bfps_09_insight.png){full}
> **Key insight**: One adjacent summary swap **folds** zigzag pairs into disjoint contiguous domains
<!-- notes: 转机藏在 zigzag 的几何对称性里！看左边：R0 拿着 (C0, C7)，相邻的 R1 拿着 (C1, C6)，单个卡内部确实拼不起来。但看右边：只要 R0 把 T0 右送给 R1、R1 把 T6 左送给 R0，一轮点对点交换后，R1 就凑齐了连续区间 G_0 = T0 x T1，R0 就凑齐了连续区间 E_3 = T6 x T7！整条序列的 token 完全不用动，只是把两段摘要折叠进互不重叠的奇偶设备域。 -->

# Folded dual-domain scan raises three concrete challenges
%% beat: challenges
- **❶ Non-contiguous pairs**: How to fold chunks without moving tokens or gathering `O(PD)`?
- **❷ Cross-half dependency**: How to scan both halves concurrently when half 2 needs `G`?
- **❸ Missing partner prefix**: How to deliver both prefixes and hide `log2(P)+1` P2P latency?
> Each challenge maps 1:1 to a BFPS stage and its overlap pipeline
<!-- notes: 这个想法看似简单，但要落成可扩展的分布式算子，需要解决三个具体挑战：第一，如何在不搬运 token、也不做 O(PD) 收集的前提下把块折叠连续；第二，后半段所有块都依赖前半段总摘要 G，如何让两半仍然并行扫描而不把深度翻倍；第三，扫完后奇偶域各自缺对方的一半前缀，如何一轮补齐并隐藏多轮 P2P 延迟。 -->

# BFPS runs three stages plus head-group pipelining
%% beat: overview
![BFPS system overview: Stage 1 pairwise folding, Stage 2 dual-domain scans, Stage 3 leftward distribution, plus 2-head-group pipeline overlay](figures/bfps_10_overview.png){full}
<!-- notes: 这是 BFPS 的全局架构图，后续三个探索环节会逐一放大这三个虚线阶段。Stage 1 相邻奇偶卡交换一次摘要，形成连续两块区间；Stage 2 奇数卡扫前半段、偶数卡并发扫后半段，共 log2(P)-1 轮；Stage 3 全员向左发一轮前缀并在本地恢复输入状态。最底下横贯三阶段的黄色条是 2-Head-Group 流水线，把 P2P 通信与仿射复合重叠起来。 -->

# ❶ Non-contiguous pairs block ordered affine composition
%% beat: quest
![Challenge 1 on R0..R3: R0 cannot compose T0 with T7 directly because chunks C1..C6 sit between them](figures/bfps_11_q1_prob.png){full}
<!-- notes: 进入第一个挑战：折叠成对区间。在四卡示例里，R0 是偶数卡拿 C0 和 C7，R1 是奇数卡拿 C1 和 C6，R2 拿 C2 和 C5，R3 拿 C3 和 C4。因为复合不满足交换律，R0 绝不能直接算 T0 x T7，那会跳过中间六块。我们必须先让真正相邻的 T0 与 T1、T6 与 T7 相遇。 -->

# ❶ Strawman: gather summaries or un-zigzag tokens
%% beat: strawman
![Two strawmen fail: gathering summaries incurs O(PD) buffer; moving tokens destroys MLA causal balance](figures/bfps_12_q1_straw.png){full}
<!-- notes: 最容易想到的两种笨办法都不行。左边做法 A 是像 KCP/FLA-CP 那样把所有摘要收集到每张卡再重排，结果直接退化回 O(PD) 缓冲区；右边做法 B 是干脆在 KDA 层前把 token 重排成连续布局，算完再排回来，这不仅带来巨量 Q/K/V/O 通信开销，还会破坏后续全注意力层的因果均衡。 -->

# ❶ Stage 1 swaps one summary to fold adjacent pairs
%% beat: quest
![bfps_13_q1_fold step 1](figures/bfps_13_q1_fold_s1.png){full}
--
![bfps_13_q1_fold step 2](figures/bfps_13_q1_fold_s2.png){full}
--
![bfps_13_q1_fold step 3](figures/bfps_13_q1_fold_s3.png){full}
%% caption: Stage 1 (Eq. 4): 1 parallel P2P round; received single-chunk summaries T_2k / T_2j are retained for Stage 3
<!-- notes: 来看 Stage 1 的三步构建动画。第一步，每张卡本地先算出两个分块的摘要：R0 有 (T0, T7)，R1 有 (T1, T6)，R2 有 (T2, T5)，R3 有 (T3, T4)。第二步，仅需一轮并行点对点交换：每对相邻卡 (2k, 2k+1) 中，偶数卡向右发前半块摘要（T0、T2），奇数卡向左发后半块摘要（T6、T4）。第三步，奇数卡立刻复合出前半段区间 G_0 = T0 x T1、G_1 = T2 x T3；偶数卡复合出后半段区间 E_3 = T6 x T7、E_2 = T4 x T5，同时各自保留收到的那一份单块摘要供 Stage 3 恢复使用。 -->

# ❷ Second half needs the full first-half summary G
%% beat: quest
![Challenge 2: odd domain produces local H_k^odd and total G while even domain needs G only at the end](figures/bfps_14_q2_prob.png){full}
<!-- notes: 折叠完成后进入第二个挑战。此时奇数域握着前半段 G_0..G_(P/2-1)，偶数域握着后半段 E_(P/2)..E_(P-1)。由于后半段每个块的最终前缀都必须左乘前半段总摘要 G = T[0:P-1]，如果傻等奇数域先扫完拿到 G 再启动偶数域扫描，总通信深度就会翻倍到 2 log2(P) 轮。其实因为复合满足结合律，偶数域完全可以先独立算出后半段内部的相对前缀 H_j^even。 -->

# ❷ Stage 2 scans odd and even domains in parallel
%% beat: quest
![bfps_15_q2_scan step 1](figures/bfps_15_q2_scan_s1.png){full}
--
![bfps_15_q2_scan step 2](figures/bfps_15_q2_scan_s2.png){full}
--
![bfps_15_q2_scan step 3](figures/bfps_15_q2_scan_s3.png){full}
%% caption: Stage 2 (Eqs. 5-6) shown for P=8: log2(P)-1 = 2 concurrent rounds; only 2 summaries kept per rank
<!-- notes: 这张 P=8 的三步动画展示了 Stage 2 如何在 log2(P)-1 轮内同时扫完两个域。第一步初始状态：左侧蓝框奇数卡按升序持有 G0..G3，右侧橙框偶数卡按降序持有 E7..E4。第二步第 s=0 轮（步长 d=1）：奇数卡做双向 XOR 交换同时更新局部区间与前缀；偶数卡只向左单向传递。第三步第 s=1 轮（步长 d=2）：所有奇数卡同时收敛到总摘要 G=T[0:7] 和各自前半段排他前缀 H^odd；同时所有偶数卡也拿到了各自的 E_j 和 H^even。全程每张卡只存两个临时摘要，旧的收包复合完立刻丢弃。 -->

# ❸ Each domain misses its partner chunk's prefix
%% beat: quest
![Challenge 3: even rank 2k lacks G and H_k^odd; odd rank 2k+1 lacks H_j^even which equals E_(j-1) on rank 2k+2](figures/bfps_16_q3_prob.png){full}
<!-- notes: Stage 2 结束后，进入第三个挑战：前缀拼合。看左右两个方框：偶数卡 2k 手里有 E_j、H_j^even 和留存的 T_2j，但缺前半段的 G 和 H_k^odd；奇数卡 2k+1 手里有 G、H_k^odd 和留存的 T_2k，却缺自己后半块的前缀 H_j^even。关键的下标对齐在于：H_j^even 恰好等于 E_(j-1)，而 E_(j-1) 正好住在右邻的偶数卡 2k+2 上！ -->

# ❸ Stage 3 shifts prefixes leftward in one round
%% beat: quest
![bfps_17_q3_dist step 1](figures/bfps_17_q3_dist_s1.png){full}
--
![bfps_17_q3_dist step 2](figures/bfps_17_q3_dist_s2.png){full}
--
![bfps_17_q3_dist step 3](figures/bfps_17_q3_dist_s3.png){full}
%% caption: Stage 3 (Eq. 7): every rank r>0 sends leftward to r-1 concurrently, then recovers both prefixes locally
<!-- notes: 来看 Stage 3 的三步动画。第一步展示了 Stage 2 完成后 R0..R3 各自持有的摘要。第二步是仅需一轮的全局左移：每个 r>0 的卡同时向 r-1 发一条消息——奇数卡把 (G, H_k^odd) 发给左边的偶数卡，偶数卡把 E_j（即邻居所需的 H^even）发给左边的奇数卡。第三步，每张卡结合 Stage 1 保留下来的单个摘要 T_2j 或 T_2k，直接按 Eq. 7 在本地拼出自己两个分块各自的精确排他前缀 H_i（绿框），边界卡 R3 的 H_2^e 取单位元 I，随后本地计算 S_i^in = H_i(S_init)。 -->

# ❸ Two head groups overlap P2P with composition
%% beat: quest
![Two-level pipeline: Stage 1 overlaps async P2P with local T_stay; Stages 2-3 alternate two head groups on Comm S0/S1](figures/bfps_18_q3_pipeline.png){full}
<!-- notes: 即使只有 log2(P)+1 轮点对点通信，如果全部串行等通信仍会暴露延迟。图里展示了 BFPS 的两级重叠流水线：在 Stage 1，每张卡先算要发出去的摘要 T_out，一算完立即在 Comm S0 流发起异步 P2P，同时计算本地保留的另一块 T_stay。在 Stage 2 和 3，利用注意力头相互独立的特性，把头切成 HG0 和 HG1 两组，分别绑定 Comm S0 和 S1 两个通信流，让一组发包的同时另一组做仿射复合，既隐藏了延迟又保持单次传输粒度足够大。 -->

# Forward and backward reuse BFPS via reversal symmetry
%% beat: together
![Putting it together: forward 3-stage pipeline plus backward pass swapping local summaries to reuse identical BFPS scan](figures/bfps_19_together.png){full}
<!-- notes: 把所有机制合在一起，就是一张完整的单步数据流图：前向本地算摘要后依次过 Stage 1 折叠、Stage 2 双域并发扫描、Stage 3 左移恢复，拿到两个精确边界状态后完成输出更新。反向传播只需要利用 zigzag 的前后反转对称性，在每张卡本地交换两个反向摘要，就能原封不动复用同一套 BFPS 三阶段扫描！总复杂度固定在 log2(P)+1 轮、O(D log P) 通信量和 O(D) 临时显存。 -->

# Evaluation setup: 256 Ascend 950DT NPUs in FSDPTurbo
%% beat: eval-setup
- **Cluster & stack**: up to **256 Ascend 950DT NPUs**, `Ascend/FSDPTurbo` (PyTorch FSDP2)
- **Model & baselines**: 1B hybrid (**3 KDA : 1 MLA**); zigzag **LASP**, **KCP** (rep. AllGather), **KCP-P2P** (ablation)
- **Questions**: (1) KDA & E2E speedups? (2) Flat `O(D)` memory? (3) Weak scaling? (4) Gain vs KCP-P2P?
<!-- notes: 实验在 256 卡 Ascend 950DT 集群上用开源框架 FSDPTurbo（基于 PyTorch FSDP2）完成。端到端模型是一个 1B 混合架构，按 3 层 KDA 配 1 层 MLA 交替堆叠。由于 LASP-2 与 KCP 通信模式相同且无法处理非对角转移，ZeCO 同样不支持 KDA，所以实验主要对比适配 zigzag 的 LASP、KCP，以及消融基线 KCP-P2P（把 AllGather 换成朴素 P2P 递归加倍）。 -->

# ❶❷❸ BFPS beats LASP 4.75x and KCP 2.36x on 256 NPUs
%% beat: result
![KDA operator speedup at 16K/NPU (4.75x LASP, 2.36x KCP) and 1B hybrid E2E throughput at 1K/NPU (2.85x LASP, 1.50x KCP)](figures/bfps_chart_02_speedup.png){full}
> **Also at 2K/NPU**: **1.25x** 1B hybrid throughput vs KCP (256 NPUs; MLA memory caps E2E at 1K-2K/NPU)
<!-- notes: 核心加速比结果直接回应开头的性能痛点。左图是 256 卡 16K token/卡 的 KDA 算子前反向总耗时相对加速：BFPS 相比 LASP 快 4.75 倍，相比 KCP 快 2.36 倍（可推算出 KCP 相对 LASP 约 2.01 倍）。右图是 1B 混合模型端到端训练吞吐（1K/NPU）：BFPS 达到 LASP 的 2.85 倍、KCP 的 1.50 倍（提升 49.7%）。2K/NPU 下相比 KCP 仍有 1.25 倍增益，更长端到端序列受限于 MLA 显存未测。 -->

# ❶❷ BFPS cuts KDA scan memory 98.9% to 140 MB flat
%% beat: breakdown
![Peak KDA scan temporary memory stays ~140 MB flat vs KCP >12 GB, and KDA runtime grows only +5.9%/+3.4% from 8 to 256 NPUs](figures/bfps_chart_03_memory.png){full}
<!-- notes: 左侧验证常数级显存承诺：因为 KDA 扫描只操作仿射摘要，临时显存与序列长度无关。KCP 在 8 卡超过 0.4 GB，到 256 卡飙升至 12 GB 以上；而 BFPS 在所有 CP 规模下都稳定保持在约 140 MB/卡，256 卡相比 KCP 节省 98.9% 临时显存。右侧验证弱扩展性：卡数扩大 32 倍（8 到 256 卡），BFPS 的 KDA 算子耗时在 16K/NPU 下仅增长 5.9%，32K/NPU 下仅增长 3.4%。 -->

# ❸ Folding + dual scan beat KCP-P2P by up to 1.15x
%% beat: result
![Table 2 ablation: BFPS speedup over KCP-P2P climbs monotonically from 1.04x to 1.15x (16K) and 1.02x to 1.07x (32K) across 8..256 NPUs](figures/bfps_chart_04_ablation.png){full}
> **Why**: Naive P2P recursive doubling still pays zigzag double-state overhead; BFPS folds it away
<!-- notes: 你可能会问：如果仅仅把 KCP 的 AllGather 换成朴素 P2P 递归加倍（KCP-P2P）会怎样？这张 Table 2 消融曲线给出答案：即使去掉了 AllGather，BFPS 依然随规模扩大持续拉开差距，在 256 卡 16K/NPU 下快 1.15 倍，32K/NPU 下快 1.07 倍。这证明了奇偶折叠和双域并发扫描本身在多卡规模下带来实打实的额外收益。 -->

# Evaluation limits: single NPU vendor and 1B hybrid cap
%% beat: limits
- **Hardware**: Ascend 950DT only — no NVIDIA NVLink / NVLS / SHARP comparison
- **Scale**: MLA memory caps E2E at **1B, 1K-2K/NPU**; no empirical loss parity curve
- **Missing details**: Appendix B/C raw ms, chunk size `C`, non-power-of-two `P`, standalone repo URL
<!-- notes: 最后客观交代评估边界。第一，所有实验只在华为昇腾 950DT 上完成，尚未在 NVIDIA H200/GB200 的 NVLS/SHARP 硬件集合通信上对比。第二，受 MLA 层显存限制，端到端只测到 1B 模型和 1K-2K/卡，且论文未给出训练 loss 一致性曲线。第三，算法假设 P 为 2 的幂次，未涉及变长打包文档 reset，也没有单独开源 BFPS 仓库链接；我们在检索 HTML 时未能读取附录 B/C 原始毫秒表，因此报告未臆造绝对数值。 -->

# Summary: BFPS scales exact zigzag linear-attention CP
%% beat: summary
- **4.75x** vs LASP · **2.36x** vs KCP · **-98.9%** mem (~140 MB)
- **Insight**: Adjacent zigzag swap folds chunks into disjoint domains
- **❶** Fold · **❷** Dual scan · **❸** Shift + pipeline (**1.15x** vs KCP-P2P)
- `arxiv.org/abs/2612.46190` · `gitcode.com/Ascend/FSDPTurbo`
%% qr: https://arxiv.org/abs/2612.46190
<!-- notes: 总结全篇：BFPS 精准击中了混合模型 zigzag 分区下 KDA/GDN 上下文并行的三难困境。核心洞察是相邻奇偶卡本来就握着逻辑相邻的块，只需一轮摘要交换即可折叠为两个互不重叠的连续域，从而在 log2(P)+1 轮 P2P 和约 140 MB 常数显存内完成精确边界恢复。在 256 卡 Ascend 950DT 上实现了相对 KCP 2.36 倍算子加速、1.50 倍端到端吞吐和 98.9% 临时显存节省。感谢收看，欢迎扫码查看论文原文。 -->
