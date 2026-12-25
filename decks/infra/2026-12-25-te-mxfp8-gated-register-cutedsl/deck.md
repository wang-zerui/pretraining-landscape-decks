---
title: "Register-Resident CuTeDSL Kernel for Gated MXFP8"
authors: "Pretraining Infra Survey (Source: TransformerEngine PR #3853)"
affiliations: "NVIDIA TransformerEngine · CuTeDSL · Blackwell GB200"
venue: "Industrial Pretraining Infra Landscape (2026)"
url: "github.com/NVIDIA/TransformerEngine/pull/3853"
theme: light
font: FreeSans
accent: "#1F4E79"
problem: "#C00000"
good: "#2E7D32"
page_numbers: true
minutes: 12
---

<!-- story:
plot: P1 conventional wisdom indicted (+ P3 hidden slack: dual-axis gated MXFP8 quantization can run end-to-end inside registers)
mcguffin: "register-resident dual-axis gated quantization"
villain: SMEM round-trip staging in MXFP8GatedQuantizeG2SKernel plus ptxas per-element sigmoid range-check guards
bar: exact bitwise parity with gated_mxfp8.cuh across 8 gated ops (fwd & bwd, rowwise + colwise E8M0) at memory bandwidth on GB200
pain: 925.15 us for dSwiGLU (16384x18432) and 495.98 us for SwiGLU (16384x36864) on GB200 (239.62 us / 133.39 us at M=4096)
suitors: unfused gated op + cast (dies: extra BF16 HBM round-trip), G2SKernel SMEM staging (dies: TMA->SMEM->reg->SMEM->TMA + sync barriers, 240-925 us)
dark: colwise MXFP8 needs 32x1 blocks while rowwise needs 1x32 blocks, and bwd outputs [d_act | d_gate] — dropping SMEM naively breaks 128-col swizzled gate offsets or NaN/-inf sigmoid parity
turn: an 8x32 CTA already maps each thread to 4x8 values covering both 1x32 and 32x1 blocks in registers via quantize_mxfp8_rmem_tile_bidimensional, while min_nan_bf16x2 >= -80 holds per thread row (measured on GB200 in PR #3853)
tags: ❶ Quantize both axes in registers  ❷ Offset gate scales when N%128==0  ❸ Guard fast-rcp per 8-col thread row
release: 2.17x speedup on dSwiGLU (925.15 -> 426.00 us at 16K; 2.04x at 4K) and 1.68x on SwiGLU (495.98 -> 295.18 us at 16K; 1.60x at 4K) on GB200
url: https://github.com/NVIDIA/TransformerEngine/pull/3853
-->

# Gated MLPs fuse activation and dual-axis MXFP8 quantization
%% beat: hook
![Gated MLP pipeline: BF16 act and gate halves into fused activation and rowwise/colwise E4M3](figures/d1_01_hook_gated.png){right 55%}
- Fused kernels output rowwise (`FC2` fwd) + colwise (`FC2` wgrad) E4M3
- Covers `SwiGLU`, `GeGLU`, `SiTU-GLU`, and clamped `SwiGLU`
- Dominates transformer MLP memory traffic on Blackwell
<!-- notes: 在现代大模型预训练的 MXFP8 流程中，门控激活层必须同时生成前向与权重梯度所需的行向和列向 E4M3 量化张量。右侧展示了融合核的典型数据流：输入 BF16 的 act 与 gate 两半张量，经过 SwiGLU 或 SiTU-GLU 等门控算子后，一次性输出行向 1x32 与列向 32x1 分块缩放的 FP8 结果，避免中间激活落盘。 -->

# Baseline gated MXFP8 takes up to 925 us on GB200
%% beat: stakes
%% big: 925 us
%% sub: on dSwiGLU 16384x18432 (496 us SwiGLU fwd; 240 us / 133 us at M=4096)
%% source: NVIDIA/TransformerEngine PR #3853 (GB200, median of 500 calls, L2 flushed)

# Dual-axis MXFP8 couples orthogonal blocks and two backward halves
%% beat: background
![Dual-axis MXFP8 layout: 1x32 rowwise vs 32x1 colwise blocks, and Fwd vs Bwd width](figures/d1_02_bg_dual_axis.png){full}
> Backward writes `[d_act | d_gate]` (`[M, 2N]`) in both rowwise and colwise directions
<!-- notes: 这张图说明两个核心背景约束。左半部分展示 MXFP8 的双向分块缩放：行向缩放沿 1x32 行块求最大绝对值，由同一行上的 4 个线程协作完成；列向缩放沿 32x1 列块归约，跨越 8 个 warp 纵向覆盖 32 行。右半部分对比前向与反向宽度：前向将 [M, 2N] 缩减为 [M, N]，而反向必须为 act 和 gate 两个半区写出完整 [M, 2N] 的双向量化输出。 -->

# Running example: 32x256 CTA band over 4K and tail shapes
%% beat: background
![Running example: 4096x36864 main vs 993x7200 tail mapped to 32x256 CTA (4x8 per thread)](figures/d1_03_toy_tile.png){full}
<!-- notes: 全篇演示固定使用这两个来自 PR #3853 基准测试的运行示例。左侧是主形状 M=4096、N=18432（满足 N%128==0）以及带边界尾部的 993x7200（N%128!=0）。右侧是线程块映射：每个 CTA 含 8 个 warp 共 256 线程，负责 32x256 块，其中每个线程正好持有 4 行乘 8 列的寄存器片段（即 4 个 Int32 打包的 BF16 对）。 -->

# Unfused gated activation + cast pays an extra HBM round-trip
%% beat: suitor
![Suitor 1: unfused SwiGLU materializes BF16 intermediate to HBM before cast](figures/d1_04_suitor_unfused.png){right 55%}
- Kernel 1 writes BF16 `[M, N]` (or `[M, 2N]` in bwd)
- Kernel 2 re-reads the full tensor to quantize
- Doubles global memory traffic on bandwidth-bound ops
<!-- notes: 第一个对比基线是不融合的传统实现：先启动一个核函数计算 SwiGLU 或 dSwiGLU 并把 BF16 结果写回高带宽显存 HBM，再启动第二个核函数重新读取该结果做行向与列向 MXFP8 量化。由于门控激活与量化都是典型的访存密集型算子，额外的整张量全局读写会直接加倍显存带宽消耗。 -->

# Stock `G2SKernel` stages every tile through shared memory
%% beat: suitor
![Suitor 2: CuTeDSL G2SKernel stages tiles through SMEM with proxy fences and barriers](figures/d1_05_suitor_g2s.png){right 55%}
- TMA loads inputs to SMEM; threads compute in registers
- Writes `sX_out` back to SMEM, fences proxy, syncs CTA
- Costs `240–925 us` on `dSwiGLU` (`133–496 us` fwd)
<!-- notes: 第二个基线是主分支上的 CuTeDSL 共享内存核 MXFP8GatedQuantizeG2SKernel。虽然它把激活与量化融进同一个核函数，但为了复用通用 SMEM 量化器，每个线程算完激活后不得不写回共享内存 sX_out，再加一次异步代理栅栏和整块同步，量化后通过 SMEM 和 TMA 写回全局内存，导致反向在 GB200 上仍需 240 至 925 微秒。 -->

# SMEM round-trips and per-element `rcp` guards stall gated MXFP8
%% beat: villain
![Villain: per-element IEEE sigmoid range checks plus double SMEM staging in dSwiGLU](figures/d1_06_villain.png){full}
> Neither Tensor Cores nor DRAM limit speed: ==SMEM staging== and ==rcp guards== dominate
<!-- notes: 拆解根因可以看到两个串行瓶颈。首先，CuTeDSL 的默认 sigmoid 使用严格 IEEE 倒数，ptxas 会在每个元素上插入范围判断与慢速分支，占前向指令数约三分之一。其次，线程把结果从寄存器写进共享内存再读出量化并同步，而在反向 dSwiGLU 中对 [d_act | d_gate] 两半区各走一遍，使延迟几乎翻倍。 -->

# Keeping SMEM wastes 2x latency; naive G2R breaks swizzles and NaNs
%% beat: dark
![Dark moment: (a) keep SMEM -> 240-925 us latency (b) naive G2R -> corrupts N%128!=0 swizzle and x<-80](figures/d1_07_dark_dilemma.png){full}
<!-- notes: 这造成了明显的两难困境。面板 a 中如果继续保留共享内存与逐元素守卫，虽能正确处理任意列数与极小值，但只能维持 240 到 925 微秒的高延迟。面板 b 中如果盲目去掉共享内存并强制开启快速倒数，当反向采用 GEMM 重排缩放且 N 不能被 128 整除时，gate 半区偏移会跨入同一 128 列块而出错；遇到低于 -80 或 NaN 输入时也会破坏逐比特一致性。 -->

# GB200 profile: backward pays nearly 2x forward SMEM cost
%% beat: observation
![Baseline G2SKernel latency on GB200 across SwiGLU, GeGLU, and dSwiGLU shapes](figures/d1_chart_profile.png){right 60%}
- `dSwiGLU` costs `1.80–1.87x` forward (`240 vs 133 us`; `925 vs 496 us`)
- SwiGLU colwise-only (`92 us`) still trails `G2SKernel` SMEM overhead
- `sigmoid` range check accounts for ~1/3 of forward instructions
<!-- notes: 这张图总结了主分支在 GB200 上各典型配置的基线耗时。可以看到无论 4K 还是 16K token，反向 dSwiGLU 的耗时都是前向 SwiGLU 的 1.80 到 1.87 倍，说明双半区重复经过共享内存与同步带来了接近翻倍的开销；同时即便只做列向输出，SwiGLU 仍受制于共享内存与逐元素倒数范围检查。 -->

# Insight: quantize both axes in registers; guard tail and `rcp` cheaply
%% beat: insight
![Existing G2SKernel vs Ours MXFP8GatedQuantizeG2RKernel skipping SMEM round-trip](figures/d1_08_insight.png){full}
> ==Register-resident dual-axis gated quantization== keeps `4x8` tiles in registers from load to store
<!-- notes: 对比图展示了核心洞察。左侧现有 G2SKernel 必须经过寄存器到共享内存再到 TMA 的往返路径；右侧新方案 MXFP8GatedQuantizeG2RKernel 直接将 4x8 寄存器片段送入复用的双向寄存器量化器 quantize_mxfp8_rmem_tile_bidimensional，并在入口用极低代价的 N%128==0 守卫与按行快速倒数检查保住逐比特精度。 -->

# Three challenges for bit-exact register-resident gated MXFP8
%% beat: challenges
- ❶ Quantize `1x32` rowwise, `32x1` colwise, and `[d_act | d_gate]` in registers → ==Register Bidim Quantizer==
- ❷ Keep `N%128` GEMM-swizzled gate-scale offsets valid in backward → ==Eligibility Dispatch Guard==
- ❸ Remove per-element sigmoid range checks without breaking `x < -80` / `NaN` → ==Per-Row `min_nan` Guard==

# `MXFP8GatedQuantizeEntry` dispatches `G2RKernel` before `G2SKernel`
%% beat: overview
![Overview: MXFP8GatedQuantizeEntry preferred_kernels dispatch and G2RKernel stages](figures/d1_09_overview.png){full}
<!-- notes: 这是完整架构图。入口 MXFP8GatedQuantizeEntry 按优先级依次检查 preferred_kernels：若配置为 BF16 且开启列向输出，则调用 eligible_to_dispatch 验证网格行数、列向缩放 8 字节对齐以及重排反向时的 N%128==0 条件；通过后进入绿色的 G2RKernel 执行行级快速倒数检查、寄存器双向缩放量化与 R2G 直写，不满足则零开销回退 G2SKernel。 -->

# ❶ Dual-axis blocks and `[d_act | d_gate]` strain register lifetimes
%% beat: quest
![Quest 1 problem: orthogonal 1x32 and 32x1 blocks plus two backward halves rX0 and rX1](figures/d1_10_q1_problem.png){full}
<!-- notes: 聚焦挑战一：同一个 32x256 块内同时存在 1x32 行向块和 32x1 列向块，方向完全正交；而在反向计算时，每个线程计算完后手上同时握有 d_act（rX0）和 d_gate（rX1）两个半区。如果继续采用共享内存转置或尝试同时展开两个半区的量化状态，寄存器占用与同步成本都会飙升。 -->

# ❶ Strawman: multi-band CTA walk halves grid parallelism at 4K
%% beat: strawman
![Quest 1 strawman: multi-band CTA loop copied from table kernel stalls 4K occupancy](figures/d1_11_q1_straw.png){full}
<!-- notes: 第一个直观做法是沿用非门控查表核的持久化多行带循环，让一个 CTA 顺序遍历多个 32 行条带以摊薄开销。但门控寄存器核并不依赖共享内存激活表，没有任何 per-CTA 初始化需要摊销；在 4096 token 规模下，多条带循环反而使网格并发度减半，尤其拖慢反向吞吐。 -->

# ❶ `G2RKernel` runs 1 band/CTA and quantizes `rX0`, `rX1` in registers
%% beat: mechanism
![Register quantizer step 1: 1 band/CTA loads 4x8 BF16 into registers](figures/d1_12_q1_mech_s1.png){full}
--
![Register quantizer step 2: factored quantize_mxfp8_rmem_tile_bidimensional](figures/d1_12_q1_mech_s2.png){full}
--
![Register quantizer step 3: sequential rX0 then rX1 R2G stores](figures/d1_12_q1_mech_s3.png){full}
> One `32x256` band per CTA (`4 CTAs/SM`, `64 regs/thread`); outputs match CUDA bit-for-bit
<!-- notes: 看机制一的三步构建。第一步，取消多条带循环改为每个 CTA 只处理一个 32x256 条带，将每个 SM 的常驻 CTA 设为 4 个、每线程控制在 64 寄存器，直接加载 4x8 BF16 对并在 FP32 中算出 rX0 与 rX1。第二步，调用从 bidimensional 核抽离复用的 quantize_mxfp8_rmem_tile_bidimensional，通过 warp shuffle 完成 1x32 行归约，由 8 个 warp 完成 32x1 列归约与直接写回。第三步，反向先量化 rX0 再量化 rX1，彻底跳过共享内存。 -->

# ❷ Tail shapes break 128-col swizzled gate-scale offsets
%% beat: quest
![Quest 2 problem: N=18432 aligns on tile 144 vs N=7200 splits inside tile 56](figures/d1_13_q2_problem.png){full}
<!-- notes: 来看挑战二：当 N=18432 能被 128 整除时，d_act 的重排缩放正好占满 144 个 128 列块，d_gate 从第 144 块起始，只需简单指针偏移即可定位。但在右侧尾部形状 N=7200 中，7200 除以 128 余 32，d_gate 必须从第 56 个重排块的内部第 32 列开始写入，单纯指针偏移不再合法。 -->

# ❷ `eligible_to_dispatch` checks `N % 128 == 0` and offsets gate scales
%% beat: mechanism
![Dispatch step 1: eligible_to_dispatch checks BF16, alignment, grid, and N%128==0](figures/d1_14_q2_mech_s1.png){full}
--
![Dispatch step 2: pass runs G2RKernel with pointer offset; fail falls back to G2SKernel](figures/d1_14_q2_mech_s2.png){full}
> Swizzled bwd with `N % 128 != 0` routes to `G2SKernel`; compact `[993, 7200]` still runs `G2RKernel` (`1.56x`)
<!-- notes: 机制二的构建分为两步。第一步，入口处的 eligible_to_dispatch 在编译期要求 BF16 与 COLWISE，并在运行时检查 S_col 8 字节对齐、条带数不超过 65535，以及开启反向重排缩放时 N%128==0。第二步，通过检查的主形状及紧致缩放形状通过 derive_swizzled_scale_layout 以零拷贝指针偏移进入 G2RKernel；未通过的尾部重排反向则由 preferred_kernels 安全回退到带边界检查的 G2SKernel。 -->

# ❸ Per-element `rcp.rn` range checks cost ~1/3 of SwiGLU instructions
%% beat: quest
![Quest 3 problem: IEEE rcp.rn guard instructions vs unsafe fast_rcp on x < -80 or NaN](figures/d1_15_q3_problem.png){full}
<!-- notes: 再看挑战三：在 SwiGLU 中调用标准 IEEE sigmoid 时，ptxas 编译器会为每个元素的 1+exp(-x) 插入范围检查和慢路径分支，导致前向核约三分之一指令都耗在保护逻辑上。然而如果盲目使用无检查的快速倒数 rcp_f32_in_range，当输入小于 -80、为负无穷或 NaN 时就会超出 [1, 2^126) 区间而产生错误结果。 -->

# ❸ `row_takes_fast_rcp` folds 8 BF16 elements with `min_nan_bf16x2`
%% beat: mechanism
![Fast-rcp step 1: fold 4 Int32 pairs per thread row using min_nan_bf16x2 >= -80](figures/d1_16_q3_mech_s1.png){full}
--
![Fast-rcp step 2: warp-uniform loop picks FAST_RCP=True vs exact division fallback](figures/d1_16_q3_mech_s2.png){full}
> Tested over every BF16 `act` value: bitwise identical to IEEE `rcp.rn` on all valid inputs
<!-- notes: 机制三用极轻量的行级守卫化解这一矛盾。第一步，针对每个线程持有的 8 列一行（即 4 个 Int32 打包 BF16 对），调用三次 min_nan_bf16x2 指令折叠求出整行最小值并与阈值 -80 比较，只要有任意元素小于 -80 或为 NaN 即返回 0。第二步，内核通过两次单次或零次循环在 warp 统一路径下分支：正常行执行无范围检查的 FAST_RCP=True，极端行自动走精确除法，实现 100% 逐比特一致。 -->

# Putting it together across main and tail gated MXFP8 calls
%% beat: together
![End-to-end execution across SwiGLU 4096x36864, dSwiGLU 4096x18432, and tail 993x7200](figures/d1_17_together.png){full}
<!-- notes: 把三个机制串联到运行示例上：第一行前向 SwiGLU [4096, 36864] 通过检查后由 row_takes_fast_rcp 放行快速倒数，经寄存器双向定量器一次写回；第二行反向 dSwiGLU [4096, 18432] 利用 N%128==0 做指针偏移，分两趟直接在寄存器量化 [d_act | d_gate]；第三行尾部重排反向 [993, 7200] 被守卫拦截并无损回退至 G2SKernel，而其紧致缩放模式仍走 G2RKernel。 -->

# Evaluation: GB200 benchmarks and bitwise verification
%% beat: setup
- **Hardware & setup**: 1× NVIDIA GB200 (`BF16` in, `E4M3` out, median of 500 calls, L2 flushed; CUPTI-verified)
- **Baseline**: `NVIDIA/TransformerEngine` `main@7e06fef2` (`MXFP8GatedQuantizeG2SKernel`)
- **Q1** Speedup on `SwiGLU`/`dSwiGLU` · **Q2** Variants & tails · **Q3** Bitwise parity & fallback boundaries

# Up to 2.17x faster `dSwiGLU` and 1.68x faster `SwiGLU` on GB200
%% beat: result
![GB200 median kernel time: SwiGLU 1.60-1.68x and dSwiGLU 2.04-2.17x faster than G2SKernel](figures/d1_chart_e2e.png){right 60%}
- ❶+❷+❸ `dSwiGLU` `16K`: `925.15 → 426.00 us` (**2.17x**)
- `dSwiGLU` `4K`: `239.62 → 117.70 us` (**2.04x**)
- `SwiGLU` `16K`: `495.98 → 295.18 us` (**1.68x**); `4K`: **1.60x**
> CUPTI kernel time matches; no SMEM staging or sync barriers in `G2RKernel`

# Breakdown: gains hold across compact scales, colwise-only, and tails
%% beat: breakdown
![GB200 speedup across all 10 tested gated MXFP8 ops from 1.09x (GeGLU) to 2.17x (dSwiGLU)](figures/d1_chart_variants.png){right 60%}
- ❶ Compact scales `dSwiGLU`: **1.97x** (`4K`), **2.12x** (`16K`)
- ❷ Tail `[993, 7200]` compact `dSwiGLU`: **1.56x**; `SwiGLU`: **1.33x**
- ❸ `SwiGLU` colwise-only: **1.35x**; `GeGLU` (no fast-rcp): **1.09x**

# Bitwise parity holds; non-SwiGLU and fallback paths stay intact
%% beat: overhead
![Speedup comparison of swizzled vs compact dSwiGLU, GeGLU, and 1.00x fallback paths](figures/d1_chart_parity.png){right 60%}
- **3,340** PyTorch + **2,307** C++ tests pass (`racecheck`/`synccheck` clean)
- Bitwise equal to CUDA except all-NaN scale (`0xFF` vs `0`, both NaN)
- **Boundaries**: `FP16`/`FP32`, rowwise-only, `N%128!=0` swizzled bwd stay at `1.00x` on `G2SKernel`

# Summary
%% beat: summary
- `G2SKernel` paid `240–925 us` from SMEM round-trips and per-element `rcp` range guards
- ==Register-resident dual-axis gated quantization==: ❶ `4x8` reg bidim quantizer, ❷ `N%128` scale offset, ❸ `min_nan` row guard
- Result: **2.17x** `dSwiGLU` (`925 → 426 us`), **1.68x** `SwiGLU` (`496 → 295 us`) on GB200 with bitwise parity
- `github.com/NVIDIA/TransformerEngine/pull/3853` · Thanks! Questions?
%% qr: https://github.com/NVIDIA/TransformerEngine/pull/3853
