---
title: "Ascend 950 Training Stack & 2D-UB Triton kv_round for DeepSeek-V4.1"
authors: "Pretraining Infra Survey (Source: ByteDance-Seed/VeOmni PR #1686)"
affiliations: "VeOmni · Ascend 950DT/950PR · TileLang · Triton-Ascend"
venue: "Industrial Pretraining Infra Landscape (2026)"
url: "github.com/ByteDance-Seed/VeOmni/pull/1686"
theme: light
font: FreeSans
accent: "#1F4E79"
problem: "#C00000"
good: "#2E7D32"
page_numbers: true
minutes: 12
---

<!-- story:
plot: P4 old dream, new substrate (+ P2 unnoticed fact: Ascend 192 KiB Unified Buffer & 32B DMA alignment turn GPU-ported low-precision kernels into UB spills or slow eager passes)
mcguffin: "UB-fitted persistent vector kernels"
villain: UB-unaware GPU tile sizes, float-compare NaN traps, and unstamped packed sequences
bar: train 40L DeepSeek-V4.1-Flash with bitwise-exact FP8/FP4 QAT and KV rounding on Ascend 950 NPU
pain: 3.879 ms eager FP4 indexer-Q roundtrip (9.7x slower) and 2.375 ms FP8 window KV (11.1x slower) at seq=8192
suitors: eager PyTorch roundtrip (dies: 9.7x-11.1x slower at 2.375-3.879 ms), GPU-sized 4096/8192-elem Triton tiles (dies: overflows Ascend 910B/C 192 KiB Unified Buffer under multibuffer=True)
dark: shrinking tiles leaves Ascend 950 bandwidth and 32B DMA idle; keeping GPU tiles overflows 192 KiB UB
turn: querying ubuf_size and vector_core_num dynamically selects power-of-2 UB tiles, yielding 5.6x-11.1x kv_round speedup (up to 334.9 GB/s on 950PR) and 64x 950DT 40L convergence at 76.75 GiB flat HBM
tags: ❶ Persistent 2D-UB Triton kv_round  ❷ DMA-aligned TileLang FP8/FP4 QAT  ❸ Unit-stride CANN indexer & TileLang Stage-1 ops
release: 5.6x-11.1x faster kv_round (0.024-0.401 ms, 174.8-334.9 GB/s) and 40L DeepSeek-V4.1-Flash convergence (2.6028 -> 0.4230 loss) on 64x Ascend 950DT
url: https://github.com/ByteDance-Seed/VeOmni/pull/1686
-->

# DeepSeek-V4.1 trains jointly across NVIDIA and Ascend 950DT
%% beat: hook
![DeepSeek-V4.1 joint training stack across NVIDIA and Ascend 950DT](figures/d1_01_hook.png){right 55%}
- DeepSeek-V4.1-Flash trains on **64x Ascend 950DT** (`CP=16, EP=32`)
- Uses FP8/FP4 QAT, KV rounding, DSA, mHC, and Engram
- GPU-native CUDA kernels fail or stall on Ascend NPU

# Eager kv_round spends 3.879 ms per call at seq=8192
%% beat: stakes
%% big: 11.1x
%% sub: slower in eager FP8 window KV roundtrip (2.375 vs 0.213 ms) and 9.7x slower in FP4 indexer Q (3.879 vs 0.401 ms)
%% source: ByteDance-Seed/VeOmni PR #1686 (Ascend 950PR, seq=8192, BF16)

# Running example: DeepSeek-V4.1 tensors on Ascend cores
%% beat: background
![Toy: K_win, K_idxQ, A_act, W_exp, and packed position_ids on Ascend vector core + UB](figures/d1_02_bg_toy.png){full}
<!-- notes: 这是贯穿全篇的运行示例。左侧是 DeepSeek-V4.1 训练中的三类典型张量：序列长 8192 的 KV 舍入输入 K_win 和 FP4 索引查询 K_idxQ、分块 QAT 的激活 A_act 与权重 W_exp，以及带文档边界的打包 position_ids。右侧是昇腾 NPU 的执行模型：Vector Core 通过 32 字节对齐的 DMA 将数据搬入片上 Unified Buffer（UB）后再执行向量计算。 -->

# Ascend vector cores double-buffer HBM tiles inside UB
%% beat: background
![Ascend vector core streams tiles between HBM and double-buffered Unified Buffer](figures/d1_03_bg_ub.png){right 55%}
- Vector cores load tiles via 32B-aligned DMA into **Unified Buffer**
- `multibuffer=True` doubles UB usage (Slot A + Slot B)
- Ascend 910B/C defaults to **192 KiB** UB; 950 scales UB larger
<!-- notes: 昇腾 NPU 与 GPU 最大的结构差异在于片上 Unified Buffer（UB）。为了掩盖 HBM 访存延迟，Triton-Ascend 和 TileLang 都会开启双缓冲（multibuffer=True），把 Slot A 和 Slot B 同时留在 UB 中。在 910B/C 上 UB 只有 192 KiB，而新一代 Ascend 950 拥有更大的 UB 与更多 vector core，内核必须感知这一硬件差异。 -->

# Eager PyTorch round-trips pay repeated HBM writes
%% beat: suitor
![Suitor 1: Eager PyTorch runs abs/amax, scale, and cast in separate HBM passes](figures/d1_04_suitor_eager.png){right 55%}
- `abs/amax`, `frexp` scale, and clamp launch separately
- Each stage writes full tensors back to HBM
- !!9.7x–11.1x slower!! on `K_idxQ` (`3.879 ms`) and `K_win` (`2.375 ms`)
<!-- notes: 第一个已有方案是直接用 PyTorch eager 算子实现 kv_round 和量化。每次都要先算绝对值最大值写回 HBM，再算指数缩放写回 HBM，最后做截断和 E4M3 或 E2M1 舍入写回。由于没有片上 UB 融合，序列长度 8192 时每个张量都要反复读写 HBM，在 Ascend 950PR 上比单核融合慢 5.6 到 11.1 倍。 -->

# GPU-sized Triton tiles overflow 192 KiB Ascend UB
%% beat: suitor
![Suitor 2: Porting CUDA 4096/8192-element tiles overflows 192 KiB Unified Buffer](figures/d1_05_suitor_gputile.png){right 55%}
- CUDA kernels pack `4096` or `8192` elements per block
- Double buffering exceeds `192 KiB` (`1,572,864` bits)
- !!Compile-time UB overflow!! on FP8 `4096` and FP4 `8192` tiles
<!-- notes: 第二个已有方案是把 CUDA 的 Triton block 参数直接搬到昇腾上。CUDA SM 拥有充足的寄存器与共享内存，习惯用 4096 甚至 8192 元素的 tile；但开启 multibuffer 后，FP8 的 4096 元素和 FP4 的 4096/8192 元素都会直接撑爆 910B/C 的 192 KiB UB 空间，导致编译或运行失败。 -->

# Villain: UB-blind tiles, float NaN traps, unstamped slices
%% beat: villain
![Villain: UB-blind tile sizing, unaligned QAT DMA, and unstamped packed slices](figures/d1_06_villain.png){full}
> Three hardware-hostile defaults stall NPU training: ==UB-blind tiles, non-32B DMA, and unstamped slices==
<!-- notes: 根因来自三个结构性不匹配：第一，硬编码的 CUDA tile 大小对硬件 UB 容量和核数盲目；第二，QAT 量化如果不能保证 32 字节对齐就会退化为慢速标量搬运，且普通浮点 max 在快数学模式下容易吞掉 NaN；第三，打包序列若缺少单位步长切片标记，CANN 的稀疏 MLA 就会悄悄回退到 eager 执行。 -->

# Fixed small tiles starve 950; large tiles crash 192 KiB UB
%% beat: dark
![Dark moment: (a) tiny fixed tiles waste Ascend 950 BW vs (b) large tiles overflow 192 KiB UB](figures/d1_07_dark.png){full}
<!-- notes: 这制造了一个看似无解的两难。如左图所示，如果把 tile 保守锁死在极小尺寸，910B/C 不会溢出，但到了大 UB 的 Ascend 950 上根本吃不满 HBM 带宽且容易失去 32 字节 DMA 对齐；如右图所示，若保持 4096/8192 大 tile，192 KiB 芯片就会 UB 溢出，而退回 PyTorch eager 又要忍受高达 3.879 毫秒的延迟。 -->

# Observation: 2D UB tiling cuts kv_round 5.6x–11.1x on 950PR
%% beat: observation
![Ascend 950PR seq=8192 latency: Eager 0.255-3.879 ms vs Triton 0.024-0.401 ms](figures/d1_chart_obs.png){right 55%}
- Four DeepSeek-V4.1 tensors measured on **Ascend 950PR** (`seq=8192`)
- Eager takes `2.375 ms` (FP8 Win) and `3.879 ms` (FP4 Idx Q)
- Persistent 2D-UB Triton drops them to `0.213 ms` and `0.401 ms`
<!-- notes: 这是 PR #1686 在 Ascend 950PR 上对 DeepSeek-V4.1 四个核心 KV/索引张量的实测结果。在 8192 序列长度下，Eager 路径耗时 0.255 到 3.879 毫秒；而采用持久化 2D UB 分块的 Triton-Ascend 内核把延迟压到了 0.024 到 0.401 毫秒，把原本耗时的访存瓶颈直接释放出来。 -->

# Insight: query ubuf_size and vector_core_num at runtime
%% beat: insight
![Before/after: static GPU-ported ops vs UB-fitted persistent vector kernels](figures/d1_08_insight.png){full}
> **UB-fitted persistent vector kernels**: query `ubuf_size` and `vector_core_num` once to cap 2D tiles per chip, align 32B DMA, and stamp packed slices
<!-- notes: 核心洞察非常直接：不要在编译期写死 GPU 分块尺寸，而是在运行时查询当前设备的 ubuf_size 和 vector_core_num，构建“UB 适配的持久化向量内核”。每个向量核只启动一个常驻程序，按芯片 UB 容量动态挑选 2 的幂次分块，在 UB 内完成位级量化与 32B DMA 搬运，并在打包序列上打好单位步长标记。 -->

# Three mechanisms realize UB-fitted DeepSeek-V4.1 on 950
%% beat: challenges
- ❶ **Persistent 2D-UB Triton `kv_round`** — cap tiles by `ubuf_size` and match bitwise E4M3FN/E2M1
- ❷ **DMA-aligned TileLang QAT** — 32B-aligned `T.copy` + NaN-safe `uint32` amax in `quant_asc.py`
- ❸ **Unit-stride CANN & TileLang Stage-1 ops** — stamp `_unit_stride_slices` + bind `tile_kernels`
<!-- notes: 围绕这一洞察，整个栈拆解为三个紧耦合的机制：第一，用持久化 2D-UB Triton 内核实现 bitwise 对齐的 kv_round；第二，用 32 字节 DMA 对齐与无分支 uint32 极值实现 TileLang Ascend QAT；第三，为打包序列打上 _unit_stride_slices 标记以解锁 CANN 稀疏 MLA，并接入四套 TileLang Stage-1 算子。 -->

# VeOmni Ascend 950 Stage-1 training stack overview
%% beat: overview
![VeOmni Ascend 950 Stage-1 architecture across kv_round, TileLang QAT, and CANN/TileKernels](figures/d1_09_overview.png){full}
<!-- notes: 这张总览图展示了 VeOmni PR #1686 的完整架构。最上层是统一后的 DeepSeek-V4.1 模型与算子注册层，通过延迟分发门面将 CUDA 与 Ascend 后端隔离，避免环境导入冲突；下层由三大模块协同：编号 1 的 Triton-Ascend kv_round、编号 2 的 TileLang Ascend QAT，以及编号 3 的 CANN 稀疏 MLA 与 TileKernels Stage-1 适配器。 -->

# ❶ kv_round must fit UB and match bitwise E4M3FN/E2M1
%% beat: quest
![Quest 1 problem: kv_round handles contiguous/strided slices under UB cap and bitwise parity](figures/d1_10_q1_problem.png){right 55%}
- Handles `K_win` (FP8, `blk=32/64`) and `K_idxQ` (FP4, `blk=32`)
- Must support non-contiguous 2D strided slices (`IS_CONTIGUOUS=False`)
- Must preserve `-0.0` signbit and exact E4M3FN / UE8M0 rounding
<!-- notes: 进入第一个机制：kv_round。它不仅要处理连续存储的张量，还要支持非连续的二维步长切片视图。同时，在双缓冲开启的情况下不能超出 192 KiB 芯片的 UB 容量限制，并且必须在数值上与 CPU 参考实现逐比特一致，包括保留负零符号位以及精确的 OCP E4M3FN 和 UE8M0 舍入规则。 -->

# ❶ Query UB, launch N_VC programs, round bitwise in UB
%% beat: mechanism
![d1_11_q1_mech step 1](figures/d1_11_q1_mech_s1.png){full}
--
![d1_11_q1_mech step 2](figures/d1_11_q1_mech_s2.png){full}
--
![d1_11_q1_mech step 3](figures/d1_11_q1_mech_s3.png){full}
<!-- notes: 我们分三步拆解 kv_round 内核。第一步，启动前查询 vector_core_num 与 ubuf_size；若是 192 KiB 设备，_select_groups_per_tile 把分块限制在 512 到 2048 元素之间防止溢出，而在大 UB 的 Ascend 950 上则放宽到 4096 或 8192 元素吃满带宽。第二步，仅按 min(total_tiles, N_VC) 启动持久化的向量核网格，每个核在循环内用 IS_CONTIGUOUS 快速路径或行列偏移处理多组二维块，并用 multibuffer=True 流水并行。第三步，在片上寄存器中先用位运算将 amax/448 上取整到 2 的幂次（UE8M0），再通过 _triton_round_e4m3_bits 或 E2M1 最近偶数网格完成精确位级舍入后写回。 -->

# ❷ Ascend QAT needs 32B DMA bursts and NaN-safe amax
%% beat: quest
![Quest 2 problem: unaligned DMA and fast-math float comparisons break Ascend QAT](figures/d1_12_q2_problem.png){right 55%}
- Splits `quant.py` into lazy `quant_cuda.py` and `quant_asc.py`
- TileLang `T.copy` requires `bytes % 32 == 0` for fast DMA
- Branchy float comparisons can drop `NaN` in `amax` reductions
<!-- notes: 第二个机制解决训练中的前向/反向伪量化（QAT）。VeOmni 首先把原本耦合的 quant.py 拆分为 CUDA 与 Ascend 两个延迟加载后端。在昇腾向量核上写 TileLang 内核有两个关键陷阱：一是 TileLang 的高效块拷贝 T.copy 要求分块字节数必须是 32 的倍数；二是普通的浮点比较在部分编译优化下可能吞掉 NaN，破坏训练异常检测。 -->

# ❷ Budget UB for 32B DMA; take amax via uint32 bits
%% beat: mechanism
![d1_13_q2_mech step 1](figures/d1_13_q2_mech_s1.png){full}
--
![d1_13_q2_mech step 2](figures/d1_13_q2_mech_s2.png){full}
<!-- notes: 看 TileLang Ascend QAT 的两步解法。第一步，_select_row_tile_groups 根据 32 KiB 行预算和 96 KiB 块预算，从 128 组起逐次减半挑选分块数，只有当输入、输出和 scale 都满足 32 字节对齐时才启用高速 T.copy DMA 路径将整块搬入共享 UB。第二步，在 T.SimtVF 向量循环中，_abs_fp32_bits 通过 0x7FFFFFFF 掩码把 FP32 转为 uint32 幅度比特：因为 IEEE-754 正数和 NaN（> 0x7F800000）在 uint32 下天然保持单调序，一次无分支整数 T.max 就能正确传播 NaN，随后直接算出 E8M0 缩放因子并完成 FP8 或打包 MXFP4（float4_e2m1fn_x2）转换。 -->

# ❸ Unstamped packed sequences disable CANN sparse MLA
%% beat: quest
![Quest 3 problem: packed position_ids without _unit_stride_slices drop CANN DSA to eager](figures/d1_14_q3_problem.png){right 55%}
- Under `CP=16`, ranks gather packed `position_ids` across docs
- Missing `_unit_stride_slices = True` silently disables `cann` DSA
- Also lacks Ascend 950 bindings for `mhc`, `swiglu`, `engram`, `router`
<!-- notes: 第三个机制面向整体模型层面的融合执行。在 CP=16 长序列打包训练中，各卡会汇总完整的 position_ids。PR 评审中发现一个关键问题：如果张量上缺少 _unit_stride_slices 标记，CANN 的 DSA 索引器会静默回退到慢速 eager 路径。此外，DeepSeek-V4.1 特有的 mHC、门控 MLP、Engram 门控和路由器也亟需接入 Ascend 950 的 TileKernels 算子。 -->

# ❸ Stamp unit-stride slices and bind TileKernels Stage-1
%% beat: mechanism
![d1_15_q3_mech step 1](figures/d1_15_q3_mech_s1.png){full}
--
![d1_15_q3_mech step 2](figures/d1_15_q3_mech_s2.png){full}
<!-- notes: 解法分两步落地。第一步，在 DeepseekV41Model 前向中，优先直接读取 packed_sequence_slices，若未提供则扫描 position_ids==0 的边界，打上 _sequence_slices 与 _unit_stride_slices=True，让 CANN 稀疏注意力直接复用预计算的 _cann_causal_runs 元数据而无需主机同步。第二步，在 veomni/ops/kernels 下接入四个 TileKernels Stage-1 适配器：mhc 多流混合、clamped SwiGLU 前反向、翻转 token_mask 极性的 engram/gate，以及融合 sqrtsoftplus 的 DeepSeek-V4.1 top-k 路由器。 -->

# Putting it together: 40L DeepSeek-V4.1 on 64x Ascend 950DT
%% beat: together
![Putting it together: end-to-end DeepSeek-V4.1 layer pipeline on 64x Ascend 950DT](figures/d1_16_together.png){full}
<!-- notes: 将三大机制串联到 64 卡 Ascend 950DT 的单层前向流程：打包输入经过单位步长标记与序列切分后，Engram 与 mHC 在 TileKernels 上完成多流混合；注意力阶段由 CANN RoPE、CANN 索引器和 sparse_flash_mla 接管，配合 Triton-Ascend 2D-UB kv_round 完成 FP8/FP4 量化舍入；MoE 阶段由 TileLang 路由器、32B 对齐 QAT 和 fused_npu 专家算子接力完成，全程保持零 host 同步与逐比特参考一致性。 -->

# Eval covers 950PR kernels, 64x 950DT SFT, and parity
%% beat: eval_setup
- **Ascend 950PR (seq=8192, BF16)**: 4 `kv_round` shapes (`FP8` window + `FP4` compressed/indexer)
- **64x Ascend 950DT (CANN 9.3.0)**: 50-step 40L SFT + 5-step 4L QAT (`FP4`)
- **Parity**: 21 V4.1 CPU tests + NPU `kv_round`, QAT, `mhc`, CANN DSA checks
<!-- notes: 实验评估分为三个层次：微基准在 Ascend 950PR 上测试 8192 长度的四个核心 kv_round 形状；端到端训练在 64 卡 Ascend 950DT 集群（CANN 9.3.0）上运行完整 40 层 DeepSeek-V4.1-Flash 50 步 SFT 以及 4 层全量化 QAT+FP4 训练；同时通过了 21 项 V4.1 CPU 单元测试和 NPU 算子逐比特对齐校验。 -->

# Triton kv_round speeds up 5.6x–11.1x (up to 334.9 GB/s)
%% beat: result
![Ascend 950PR kv_round speedup (5.6x-11.1x) and bandwidth (174.8-334.9 GB/s)](figures/d1_chart_kv_speedup.png){right 55%}
- FP8 window (`8192x8x256, bs=32`): `2.375 -> 0.213 ms` (**11.1x**, `315.0 GB/s`)
- FP4 comp KV (`8192x512, bs=16`): `0.368 -> 0.066 ms` (**5.6x**, `255.6 GB/s`)
- FP4 idx K / Q (`bs=32`): **10.6x** (`0.024 ms`) and **9.7x** (`0.401 ms`, `334.9 GB/s`)
<!-- notes: 看 Ascend 950PR 的实测加速比与有效带宽。左侧柱状图显示四个形状相对 eager 实现全部取得显著加速：FP8 窗口 KV 达到 11.1 倍，FP4 压缩 KV 达到 5.6 倍，FP4 索引器 K 和 Q 分别达到 10.6 倍和 9.7 倍。右侧显示持久化 2D-UB 核在索引器 Q 上跑出了最高 334.9 GB/s 的有效访存带宽。 -->

# 64x 950DT converges cleanly at flat 76.75 GiB HBM
%% beat: result
![64x Ascend 950DT 40L SFT loss (2.6028 -> 0.4230) and 4L QAT FP4 loss (14.5589 -> 12.5052)](figures/d1_chart_e2e_hbm.png){right 55%}
- **40L DeepSeek-V4.1-Flash (64x 950DT, 50 steps)**: `train/loss 2.6028 -> 0.4230`
- `val/loss` reaches `1.7226` with flat **76.75 GiB** allocated HBM
- **4L QAT (moe=fp4, kv_round=triton, 5 steps)**: `14.5589 -> 12.5052`
<!-- notes: 再看 64 卡 Ascend 950DT 集群的端到端表现。左图是完整 40 层 DeepSeek-V4.1-Flash 搭配 CANN RoPE 与 Stage-1 算子的 50 步训练：训练损失从 2.6028 平滑降至 0.4230，最低验证损失 1.7226，且全程显存稳定在 76.75 GiB 无抖动。右图验证了 4 层开启 FP4 MoE QAT 与 Triton kv_round 的联合训练同样稳定收敛。 -->

# Scope limits: alignment fallbacks, 910B/C & GPU deltas open
%% beat: overhead
![Evaluation boundaries and fallback paths across kv_round, TileLang QAT, and runtime scope](figures/d1_17_limits.png){full}
<!-- notes: 诚实交代适用边界与未披露项：非连续转置输出会触发 kv_round 回退；未满足 32 字节对齐时 TileLang QAT 会回退到逐元素访问；engram_gate 要求四流与隐藏维度整除 128。此外，PR 未披露 910B/C 上的延迟对比、独立 QAT 算子微基准以及 64 卡相对 GPU 集群的端到端 step time 对比，且当前仅覆盖训练与导出，尚无推理生成图。 -->

# Summary: UB-fitted vector & TileLang stack for DeepSeek-V4.1
%% beat: summary
- **Insight**: Query `ubuf_size` & `vector_core_num` for UB-fitted persistent vector kernels
- ❶ `kv_round` (**5.6x–11.1x**, `334.9 GB/s`) · ❷ 32B-DMA TileLang QAT · ❸ CANN DSA + Stage-1
- **64x 950DT**: 40L DeepSeek-V4.1-Flash reaches `0.4230` loss at `76.75 GiB` HBM
- **Code**: `https://github.com/ByteDance-Seed/VeOmni/pull/1686`
<!-- notes: 总结全篇：针对 GPU 算子直接移植到昇腾遇到的 192 KiB UB 溢出与 eager 访存瓶颈，VeOmni PR #1686 通过查询硬件 UB 容量与向量核数构建持久化 2D-UB 核、32 字节对齐的位级 TileLang QAT 以及单位步长标记驱动的 CANN/TileKernels 栈，在 Ascend 950PR 上实现 kv_round 最高 11.1 倍加速，并支撑 64 卡 Ascend 950DT 稳定完成 40 层 DeepSeek-V4.1-Flash 端到端训练。 -->
