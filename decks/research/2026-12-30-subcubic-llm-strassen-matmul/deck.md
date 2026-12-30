---
title: "SubCubic-LLM: Faster LLM Inference & Training with Strassen-like MatMuls"
subtitle: "Quantized input/output sums, permutation fusion, mega-kernel overlap & dyadic caching"
authors: "Abhinav Jangda"
affiliations: "Microsoft Research (RiSE Group, Redmond)"
venue: "arXiv:2612.40290v1 (cs.DC, 24 Dec 2026)"
url: "arxiv.org/abs/2612.40290"
theme: light
font: FreeSans
accent: "#1F4E79"
problem: "#C00000"
good: "#2E7D32"
page_numbers: true
minutes: 15
---

<!-- story:
plot: P4 old dream new substrate (+ P1 indictment of cubic cuBLAS ceiling)
mcguffin: "fused sub-cubic LLM engine"
villain: extra recursive sums, halved K/2 overlap depth, and 1x static weight input-sum footprint
bar: beat cuBLAS/CUTLASS Tensor Core throughput end-to-end without hurting BF16/FP8/NVFP4 accuracy or KV batch size
pain: naive S-W hits 10^1 error in FP8/FP4, H200 TC rate drops 6.4->2.6 TFLOP/s at B*S<128, and static I^W cuts Muse Spark 816B max batch 407->338 (-16.9% derived)
suitors: naive low-prec S-W (dies: 10^1 max error in FP8/FP4), drop-in SubCuber (dies: skips SwiGLU/quant fusion & K/2 stalls NVLink), static GPU I^W (dies: 338 vs 407 batch @ 32K KV)
dark: higher precision kills Tensor Core speed, dropping I^W slows small GEMMs, K/2 exposes NVLink, and 64x16 TC drops 2.46x
turn: Theorem 1 row/col permutation P_rc(P_r(X)P_c(W))=Y fuses SwiGLU & block-quant for ALL matmuls; 7-matmul interleaving restores 0.875K overlap; FP32-dequant sums drop err to 10^-2; dyadic reclaim restores 405 vs 407 batch
tags: ❶ Quantize input/output sums in FP32  ❷ Fuse SwiGLU & quant via P_rc permutation  ❸ Overlap 7 sub-matmuls (0.875K) + dyadic cache & cutoff
release: up to -12% LoRA training time vs PyTorch FSDP, -10% to -28% P90 TTFT & -5% to -10% TBT vs vLLM on H200 (negligible accuracy drop; full pretraining NOT evaluated)
url: https://arxiv.org/abs/2612.40290
-->

# Cubic GEMM libraries already approach hardware peak
%% beat: hook
![Cubic cuBLAS and CUTLASS sit near H200 peak; Strassen-Winograd O(N^2.81) cuts 8 sub-matmuls down to 7](figures/sub_01_hook.png){right 55%}
- Matrix multiplication dominates LLM training & serving
- **cuBLAS / CUTLASS** saturate cubic `O(N^3)` Tensor Cores
- Going faster requires **sub-cubic `O(N^2.81)`** algorithms
<!-- notes: 矩阵乘是大模型训练与推理的绝对主导算子，而 cuBLAS 与 CUTLASS 已经把传统的三次方 O(N^3) 算法压榨到逼近 H200 Tensor Core 峰值。想突破理论吞吐天花板，必须引入算法复杂度更低的次三次方 Strassen-Winograd（S-W）矩阵乘——通过递归分块，把 8 次子矩阵乘降为 7 次，理论上达到 O(N^2.81)。 -->

# Naive S-W hits 10^1 error and loses 17% batch capacity
%% beat: stakes
%% big: 10^1 err / -17%
%% sub: naive S-W FP8/FP4 max error ([-1,1]) and Muse Spark 816B max batch drop (407->338, derived)
%% source: arXiv:2612.40290v1 (Sec 3 Qwen 2.5 MLP1; Table 2 Muse Spark 816B W4A16 @ 32K KV)
<!-- notes: 但直接把现成的次三次方库塞进大模型会立即撞墙：在 Qwen 2.5 MLP1（[-1,1]）上，朴素 FP8/FP4 S-W 的最大绝对误差飙升到 10 的 1 次方，完全不可用；而在 Muse Spark 816B 上，如果把静态权重输入和常驻显存，32K 上下文下的最大 batch size 会从 407 暴跌到 338（减少约 16.9%，衍生计算），同时小 batch 下 Tensor Core 效率骤降。 -->

# Running example: 2x2 quadrant split for Y = X x W
%% beat: background
![Running example: activation X, weight W, and output Y each split into 2x2 quadrants on H200 SMs with M=B*S tokens](figures/sub_02_bg_toy.png){full}
<!-- notes: 接下来整套幻灯片都围绕这张 2x2 分块运行示例展开。输入激活 X（MxK，M=B*S tokens）、权重 W（KxN）和输出 Y（MxN）都被均分为四个子块 X0..X3、W0..W3 和 Y0..Y3。这套分块被应用到 Qwen 2.5 72B（BF16）、Qwen 3.5 27B（FP8）和 Muse Spark 816B（NVFP4）的 QKV、MLP 与 MoE 矩阵乘上，部分大形状甚至递归两层。 -->

# Strassen-Winograd replaces 8 multiplies with sums
%% beat: background
![S-W pipeline in SubCuber: 8 input-sums, K1 kernel for M0, six K4 fused output-sum kernels for M1..M6, 7 output-sums](figures/sub_03_bg_sw.png){full}
<!-- notes: 这是前作 SubCuber（PLDI 2026）在 GPU 上实现 S-W 的流水线。每层递归产生 8 个输入和（X 和 W 各 4 个）、7 个子矩阵乘 M0..M6 以及 7 个输出和（O0..O2 和 Y0..Y3）。其中 K1 内核一边算 M0 一边重叠读写输入和，六个 K4 内核则把子矩阵乘和输出和融合起来。本质上是用 15 次额外加减换取少 1 次子矩阵乘（12.5% MMA）。 -->

# Naive low-precision S-W amplifies rounding error
%% beat: suitor
![Naive S-W sums quantized blocks directly causing range overflow and 10^1 max error in FP8 and FP4](figures/sub_04_suitor_err.png){full}
> Verdict: Naive S-W hits **10^-1 (BF16)** and **10^1 (FP8 / FP4)** — unusable
<!-- notes: 先看第一个直接套用方案：在 BF16、FP8 或 NVFP4 上直接对低精度块做输入和与输出和。因为不同分块有各自的缩放因子，直接相加会溢出量化范围并丢弃尾数。在 Qwen 2.5 MLP1 上，朴素 FP32 误差是 10^-3，BF16 升到 10^-1，而 FP8 和 FP4 直接爆到 10^1，彻底摧毁模型精度。 -->

# Drop-in SubCuber skips fusion and starves overlap
%% beat: suitor
![Separate quant and SwiGLU kernels add HBM traffic while halved K/2 exposes NVLink collective latency](figures/sub_05_suitor_unfused.png){full}
> Verdict: Unfused kernels lose **SwiGLU/quant fusion** and expose **NVLink** behind `K/2`
<!-- notes: 第二个方案是直接把 SubCuber 算子当作黑盒替换 cuBLAS。问题立刻暴露在两端：一方面，TensorRT-LLM、FlashInfer、MPK 等融合仅面向三次方矩阵乘，导致 S-W 前后多出独立的量化和 SwiGLU 访存；另一方面，S-W 把规约维度 K 砍成 K/2，传统的分块通信重叠窗口直接腰斩，NVLink 通信延迟被完全暴露。 -->

# Static GPU weight input-sums crowd out KV cache
%% beat: suitor
![Storing 4 level-1 weight input-sums doubles static weight footprint cutting Muse Spark 816B max batch from 407 to 338](figures/sub_06_suitor_mem.png){full}
> Verdict: `1.3 GiB/layer` static `I^W` drops max batch **407 -> 338** at 32K KV
<!-- notes: 第三个方案是在推理或 LoRA 等权重静态场景下，把提前算好的权重输入和 I^W 永久驻留在 GPU 显存里，避免重复计算。但 S-W 第一层有 4 份输入和，体积刚好等于原权重本身。在 2x8xH200 的 Muse Spark 816B（EP8）上，每层 I^W 占 1.3 GiB，而每 32K KV 只占 0.59 GiB，导致最大 batch size 从 407 被硬生生砍到 338。 -->

# Extra sums, split K, and static I^W break cubic rules
%% beat: villain
![Structural villain: four properties of recursive S-W violate assumptions built into cubic LLM serving engines](figures/sub_07_villain.png){full}
<!-- notes: 把三个失败案例归结起来，真正的结构性病根在于 S-W 打破了三次方 LLM 引擎依赖的四条前提：额外的 8 输入和与 7 输出和会放大低精度误差；象限分块打散了融合所需的成对元素布局；K/2 深度缩短了通信重叠窗口；多出来的 1 倍静态权重输入和则直接挤压 KV 缓存空间。 -->

# Precision, speed, overlap, and memory all collide
%% beat: dark
![Four-way pincer: FP32 sums slow Tensor Cores, dropping I^W slows small GEMMs, K/2 exposes NVLink, 64x16 TC drops to 2.6 TFLOP/s](figures/sub_08_dark.png){full}
<!-- notes: 这就形成了四方夹击：用 FP32 存中间和会丢掉 Tensor Core 吞吐；不缓存 I^W 会在中小 batch 抵消算法加速；照搬三次方通信重叠会在 K/2 下暴露 NVLink 延迟；而在极小 batch 解码下，Tensor Core 算力还会骤降。次三次方真的能在真实大模型系统里端到端跑赢 cuBLAS 和 CUTLASS 吗？ -->

# H200 Tensor Core rate collapses below 64x64 shape
%% beat: observation
![H200 per-SM Tensor Core throughput drops 6.4->4.2->2.6 TFLOP/s below 64x64; naive S-W FP8/FP4 error hits 10^1](figures/sub_chart_01_tc_mem.png){full}
%% caption: Left: H200 TC throughput (Sec 6.1) motivates B*S < 128 cutoff. Right: Qwen 2.5 MLP1 error in [-1,1] (Sec 3).
<!-- notes: 这两张实测图精准刻画了物理边界。左图是在 H200 上实测的单 SM Tensor Core 吞吐：在 64x256、64x128、64x64 都稳定在 6.4 TFLOP/s，一旦缩到 64x32 就暴跌到 4.2（下降 1.52 倍），64x16 更跌到 2.6（下降 2.46 倍），远远超过 S-W 少 1/7 乘法的收益，因此必须在 B*S<128 时切回三次方。右图对比了朴素与改进后的量化误差，红柱在 FP8/FP4 高达 10^1，绿柱则压平到 10^-2。 -->

# Permutations and 7-matmul scheduling unlock fusion
%% beat: insight
![Before/after: SubCubic-LLM fixes error to 10^-2, fuses SwiGLU and quant via P_rc, overlaps 0.875K, and caches I^W dynamically](figures/sub_09_insight.png){full}
> **Key insight**: `P_rc(P_r(X) P_c(W)) = Y` generalizes fusion to **all** matmuls; 7 sub-matmuls hide `0.875K` overlap
<!-- notes: 核心洞察把四个死结逐一解开：在数学上，Theorem 1 证明行列置换 P_rc(P_r(X)P_c(W))=Y 对包括三次方和次三次方在内的所有矩阵乘都成立，所以 SwiGLU 和下一层量化都能无痛融进 tile；在调度上，7 个子矩阵乘可以跨 tile 交错，把通信重叠拉升回 0.875K；再配合 FP32 反量化求和与动态可回收 I^W 缓存，就能同时赢下精度、速度与显存。 -->

# SubCubic-LLM tackles three concrete system challenges
%% beat: challenges
- **❶ Error**: Keep S-W accurate in BF16/FP8/NVFP4 on Tensor Cores
- **❷ Fusion**: Fuse SwiGLU and block-quant inside quadrant tiles
- **❸ Overlap & KV**: Hide NVLink behind `K/2` and keep KV batch size
> Each challenge maps 1:1 to a component inside SubCubic-LLM
<!-- notes: 落地这套思想面临三个明确的系统挑战：第一，如何在低精度块缩放格式下压住输入输出和误差、同时继续走 Tensor Core；第二，如何把 SwiGLU 和前后两层量化融进被拆成象限的子矩阵乘 tile；第三，如何在 K/2 深度下隐藏 NVLink 通信，并让 I^W 缓存与 PagedAttention KV 动态共存。 -->

# SubCubic-LLM integrates four mechanisms in vLLM & FSDP
%% beat: overview
![SubCubic-LLM overview: quantized sums, Theorem 1 P_rc fusion, mega kernel 0.875K overlap, and dyadic I^W cache with cutoff](figures/sub_10_overview.png){full}
<!-- notes: 这是 SubCubic-LLM 的全局架构，底层基于 SubCuber 和 CUTLASS EVT，上层同时接入 vLLM（支持 PD 分离与连续批处理）和 PyTorch FSDP（训练与 LoRA）。三个虚线框分别对应我们的三个探索环节：1 号模块负责 FP32 反量化求和，2 号模块负责基于行列置换的 SwiGLU 与量化融合，3 号模块负责单 warp 通信重叠 mega 内核及二进位可回收缓存。 -->

# ❶ Summing quantized blocks directly loses information
%% beat: quest
![Challenge 1: FP8 (128x128) and NVFP4 (16x16) blocks have distinct scales making direct addition inaccurate](figures/sub_11_q1_prob.png){full}
<!-- notes: 进入第一个挑战：低精度量化误差。Qwen 3.5 的 FP8 用 128x128 权重块配 FP32 缩放因子，Muse Spark 的 NVFP4 用更细的 16x16 块。直接对已经量化好的块做加减，一方面不同块的 scale 对不齐，另一方面输入和的值域可能超出原数据类型上限，导致 10^-1（BF16）甚至 10^1（FP8/FP4）的巨大误差。 -->

# ❶ FP32-dequant input and output sums clamp error to 10^-2
%% beat: quest
![sub_12_q1_quant step 1](figures/sub_12_q1_quant_s1.png){full}
--
![sub_12_q1_quant step 2](figures/sub_12_q1_quant_s2.png){full}
--
![sub_12_q1_quant step 3](figures/sub_12_q1_quant_s3.png){full}
%% caption: Sec 3.1: static weight checkpoints store pre-computed input-sums built from higher-precision base weights
<!-- notes: 来看 1 号机制的三步构建动画。第一步，尽量从高精度基础权重和激活出发，先乘各自缩放因子反量化到 FP32，再在 FP32 中完成输入和计算。第二步，对新得到的每个输入和分块重新计算缩放因子 max|b_ij|/FP_max，再安全量化回 BF16/FP8/FP4 以喂给 Tensor Core。第三步，Tensor Core 做 FP32 累加，所有中间和最终输出和都先升到 FP32 求和再落回 BF16。结果显示 Qwen 2.5 MLP1 最大误差统一压降到 10^-2。 -->

# ❷ Quadrant tiles separate SwiGLU and next-layer inputs
%% beat: quest
![Challenge 2: concatenated W_up and W_gate separates paired SwiGLU columns and MLP1 outputs scatter quadrants across tiles](figures/sub_13_q2_prob.png){full}
<!-- notes: 进入第二个挑战：算子融合。左边是 SwiGLU：常规权重排列是 [W_up | W_gate]，单个尾声 tile 只拿得到 up 或 gate 中的一半，没法在寄存器/共享内存里直接相乘。右边是连续层 MLP1 到 MLP2：为了在 MLP1 尾部顺手算出 MLP2 的 4 个输入和，单个 tile 必须同时凑齐 Y0、Y1、Y2、Y3 四个象限里对应位置的元素。 -->

# ❷ Strawman: existing cubic fusions leave S-W gaps
%% beat: strawman
![TensorRT-LLM/MPK miss dense MLP block-quant, FlashInfer skips input-quant fusion, separate Q writes full activations](figures/sub_14_q2_straw.png){full}
<!-- notes: 现有的融合方案都补不上这个缺口：TensorRT-LLM 和 MPK 只在 MoE 里融合了非线性和矩阵乘，没覆盖 MLP 的块缩放后量化；FlashInfer 面向三次方且不减少输入量化内核的延迟；如果退回独立量化内核，MLP1 到 MLP2 之间就得多读写一次完整的 HBM 激活。 -->

# ❷ Theorem 1 permutes inputs to fuse SwiGLU and quant
%% beat: quest
![sub_15_q2_perm step 1](figures/sub_15_q2_perm_s1.png){full}
--
![sub_15_q2_perm step 2](figures/sub_15_q2_perm_s2.png){full}
--
![sub_15_q2_perm step 3](figures/sub_15_q2_perm_s3.png){full}
%% caption: Theorem 1 & Corollary 1 (Sec 4): P_rc inverse restores layout identically for both sub-cubic and cubic GEMMs
<!-- notes: 这是论文最优雅的理论武器 Theorem 1。第一步，初始化或前序时对 X 做行置换 P_r（按 T_M/2 交错上下半块），对 W 做列置换 P_c（SwiGLU 按 ET_N/2 交错 up/gate，量化按 T_N/2 交错左右半块）。第二步，S-W 的 K4 尾声 tile 里同时就有了 up/gate 对以及全部四个输出象限。第三步，CUTLASS EVT 直接在片上做完 SwiGLU（写出量减半）和下一层输入和量化，最后用逆置换 P_rc 写回。前序量化也能藏进 M0 后面，只留 1/4 矩阵单独处理。 -->

# ❸ Halved K/2 cuts standard tile overlap window in half
%% beat: quest
![Challenge 3: naive S-W halves K iterations per sub-matmul exposing NVLink collective latency as a stall bubble](figures/sub_16_q3_prob.png){full}
<!-- notes: 进入第三个挑战的前半段：分布式通信重叠。在三次方矩阵乘里，上一块 tile 的 NVLink 通信可以藏在下一块 tile 完整的 K 次迭代里。但 S-W 把 K 维度砍成了 K/2，单次子矩阵乘的计算时间缩短一半，红色斜线区域的 STALL 泡立刻冒出来；而且 7 个独立启动的子矩阵乘内核也阻碍了跨子矩阵乘调度。 -->

# ❸ Mega kernel shifts M4/M5 for 0.875K overlap per tile
%% beat: quest
![sub_17_q3_overlap step 1](figures/sub_17_q3_overlap_s1.png){full}
--
![sub_17_q3_overlap step 2](figures/sub_17_q3_overlap_s2.png){full}
--
![sub_17_q3_overlap step 3](figures/sub_17_q3_overlap_s3.png){full}
%% caption: Sec 5 mega sub-cubic kernel: 8 compute warps + 1 TMA NVLink warp, steady-state 7K/8 = 0.875K overlap/tile
<!-- notes: 来看 mega sub-cubic 内核的三步动画：它把全部 7 个子矩阵乘融进单个内核，配 8 个计算 warp 和 1 个专职 TMA NVLink 通信的 warp。第一步先算当前 tile t 的 M0、M1、M2。第二步是关键交错：把上一 tile t-1 的 M4 和 M5 挪到 tile t 的 M2 和 M3 之间插入执行。第三步，通信 warp 并行发出 Y2、Y0、Y3、Y1 四个输出块，把 7K/2 次迭代均摊到 4 个输出 tile 上，平均每个 tile 恢复了 0.875K 的重叠深度，同样适用于 EP AllToAll。 -->

# ❸ Dyadic 4-state cache reclaims I^W as KV cache grows
%% beat: quest
![4-state machine keeps sum(KV + I^W) <= 0.9 M by evicting and re-caching T_G layer groups in dyadic order](figures/sub_18_q3_cache.png){full}
<!-- notes: 第三个挑战的后半段是静态权重输入和 I^W 的显存管理。所有 I^W 常驻在 NUMA 绑定的锁页主机内存（cudaMallocHost）里，并通过 UVA 映射信号量与 GPU 同步。图中四个状态维持总显存不超过 0.9M：KV 较小时全缓存 I^W；逼近上限时按二进位顺序（先中间层组、再半区中点，每组 T_G 层约 128 MB）逐出让位给 PagedAttention KV；大 KV 阶段按需流式预取，若解码计算时间短于传输时间则直接退回三次方；请求结束释放 KV 后再逆序预热缓存。 -->

# GPU kernels own cutoff, caching, and overlap decisions
%% beat: together
![Putting it together: Kernel 0 checks B*S < 128 cutoff, then streams I^W into Mega S-W + P_rc + TMA NVLink overlap](figures/sub_19_together.png){full}
<!-- notes: 把四个模块串起来就是 SubCubic-LLM 的端到端执行流：Kernel 0 先在 GPU 上判断 B*S 是否小于 128，是则直接切回三次方且后续内核空转跳过；否则检查 I^W 缓存命中或触发流式传输，进入融合了 FP32 反量化求和、Theorem 1 置换、SwiGLU 与块量化的 Mega S-W 内核，同时由 TMA 通信 warp 以 0.875K 深度重叠 TP/EP 集合通信。所有决策全部编译进 GPU 内核，消除 Python 控制面停顿。 -->

# Evaluation setup: 2x8xH200 DGX across three LLMs
%% beat: eval-setup
- **Hardware & baselines**: **2x8xH200 DGX**; vs **FlashInfer 0.7.0**, **vLLM**, **PyTorch FSDP**
- **Models**: Qwen 2.5 **72B** (`W16A16` FSDP8), Qwen 3.5 **27B** (`W8A8` FSDP8), Muse Spark **816B** (`W4A16` EP8/DP8/PP2, inf. only)
- **Questions**: (1) E2E speedups? (2) Error reduction? (3) KV batch retention? (4) Pretraining readiness?
<!-- notes: 实验在双机 8 卡 H200 DGX 上完成，基线涵盖 FlashInfer 0.7.0 算子、vLLM 推理引擎以及 PyTorch FSDP 训练框架。测试模型覆盖三种主流精度与架构：72B BF16（MLP2 采用两层递归）、27B FP8（混杂 Delta 与 Full Attention）和 816B MoE NVFP4（仅评估推理）。训练部分使用 LoRA 微调，因为其基础权重静态，可复用输入和缓存。 -->

# ❶❷❸ Up to 12% faster LoRA, 28% TTFT, and 10% TBT
%% beat: result
![Reported headline E2E reductions on H200: up to 12% LoRA step time vs FSDP, 10-28% P90 TTFT and 5-10% TBT vs vLLM](figures/sub_chart_02_headline.png){full}
> Negligible benchmark accuracy drop reported across datasets (Sec 7.2.2 & 7.3)
<!-- notes: 论文摘要与引言汇报的核心端到端收益如下：相比 PyTorch FSDP，每步 LoRA 微调时间最多降低 12%；相比 vLLM，预填充 P90 TTFT 降低 10% 到 28%，解码 TBT 降低 5% 到 10%，且多项基准准确率几乎无损。需要坦诚标注：本次检索到的 HTML 在 §7.2-7.4 处被截断，因此这里严格绘制摘要与 §1 给出的确切区间，不臆造各模型细分柱高。 -->

# ❸ Dyadic cache preserves 99.5% of max batch at 32K KV
%% beat: breakdown
![Table 2 Muse Spark 816B W4A16: dyadic reclaimable cache retains 405 vs 407 batch @ 32K KV and 12 vs 12 @ 1M KV](figures/sub_chart_03_quant_cache.png){full}
> Static full cache drops **407->338** (32K) and **12->10** (1M); **SubCubic-LLM matches baseline**
<!-- notes: 这张 Table 2 数据图直接验证了二进位可回收缓存的威力。在 2x8xH200 上跑 Muse Spark 816B NVFP4 推理时，红色斜线柱（静态全缓存 I^W）在 32K 到 1M 全区间都损失约 17% 的最大 batch size（例如 32K 从 407 掉到 338，1M 从 12 掉到 10）。而蓝色柱 SubCubic-LLM 在 32K 保留 405（99.5%，衍生计算），在 512K 和 1M 甚至与无缓存基线完全打平（25 与 12）。 -->

# Limits: LoRA training only and missing §§7.2-7.4 tables
%% beat: limits
- **Not full pretraining**: LoRA freezes weights (enabling `I^W` caching); full pretraining must recompute `I^W` + `dgrad/wgrad`
- **Retrieval gap**: §§7.2-7.4 per-model tables (Figs 6-7, exact acc. deltas, other S-W algos) truncated in HTML
- **Hardware scope**: H200 only — no Blackwell SM100 native FP4 Tensor Core evaluation yet
<!-- notes: 对预训练团队而言必须看清三点边界：第一，训练评估是 LoRA 微调而非从零预训练，全参预训练每步权重都在变，无法跨步缓存 I^W，还需验证反向 dgrad/wgrad 的低精度数值稳定性；第二，HTML 检索在 §7.2-7.4 截断，未能取得 Fig 6-7 和逐模型微调明细；第三，实验只在 H200 上运行，尚未涉及 Blackwell SM100 原生 FP4 Tensor Core。 -->

# Summary: SubCubic-LLM brings O(N^2.81) GEMMs to LLMs
%% beat: summary
- **-12%** LoRA step · **-10..28%** P90 TTFT · **-5..10%** TBT (H200)
- **❶** FP32-dequant sums (`10^-2` err) · **❷** `P_rc` fusion (cubic-general!)
- **❸** `0.875K` mega overlap + dyadic cache (**405/407** batch @ 32K)
- `arxiv.org/abs/2612.40290` · `github.com/microsoft/subcuber`
%% qr: https://arxiv.org/abs/2612.40290
<!-- notes: 总结全篇：SubCubic-LLM 首次把 Strassen-Winograd 次三次方矩阵乘完整接入 vLLM 和 PyTorch FSDP，用 FP32 反量化求和把低精度误差压到 10^-2，用 Theorem 1 行列置换打通了甚至可反哺三次方 GEMM 的 SwiGLU 与块量化融合，再用 0.875K 单 warp mega 内核与二进位可回收缓存守住通信重叠与 KV 容量。在 H200 上实现最多 12% LoRA 加速与 28% TTFT 降低。感谢收看。 -->
