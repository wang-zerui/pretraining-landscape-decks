---
title: "Single-Pass Forward & Fused Backward for Batch-Invariant RMSNorm"
authors: "Pretraining Infra Survey (Source: VeOmni PR #958)"
affiliations: "ByteDance Seed VeOmni · H100 Batch-Invariant Triton Kernels"
venue: "Industrial Pretraining Infra Landscape (2026)"
url: "github.com/ByteDance-Seed/VeOmni/pull/958"
theme: light
font: FreeSans
accent: "#1F4E79"
problem: "#C00000"
good: "#2E7D32"
page_numbers: true
minutes: 12
---

<!-- story:
plot: P5 root-cause detective (+ P1 overly-conservative two-pass streaming and unfused PyTorch backward under batch invariance)
mcguffin: "block-keyed register-resident single-pass and fused-row RMSNorm"
villain: two-pass HBM streaming forward (BLOCK_SIZE=1024) paired with a ~10-launch PyTorch backward creating ~6 full [N, H] fp32 intermediates
bar: bitwise batch invariance across arbitrary batch splits (torch.equal) and <=1 BF16 ULP numerical parity
pain: 16-31x backward-to-forward cost ratio (leaving up to 4.4x short-seq and 5.64x H=7168 step speedup on the table)
suitors: batch-tuned autotuning (dies: breaks bitwise batch invariance across split chunks), 2-pass Triton fwd + PyTorch bwd (dies: 2x HBM reads, 10 launches, 6 fp32 buffers, 16-31x fwd cost)
dark: tuning warps by batch breaks determinism; pushing register tiles to H=16384 hits the 65536-reg SM cliff; keeping 2-pass + PyTorch bwd stays 16-31x slower
turn: shipped LLM hidden dims fit <= 8192 (4096, DeepSeek-V3 7168, 8192) and per-row reduction order depends ONLY on BLOCK_SIZE = next_pow2(H) and num_warps(BLOCK_SIZE)
tags: ❶ Single-pass register forward  ❷ Fused per-row backward + sum(0)  ❸ Block-only warps & MAX_FUSED_COLS=8192 guard
release: 1.3-4.4x training step speedup in short-seq (S=100-200), 3.47x (H=7168 B=4 S=512), 5.64x (H=7168 B=8 S=1024) on H100-SXM-80GB
url: https://github.com/ByteDance-Seed/VeOmni/pull/958
-->

# Deterministic RL and pretraining rely on batch-invariant RMSNorm
%% beat: hook
![Batch-invariant RMSNorm: full batch B=8 and split chunks (3, 5) produce bitwise-equal forward and gradients](figures/d2_01_hook.png){right 55%}
- Batch invariance guarantees identical outputs regardless of batch size
- Essential for deterministic RL rollouts and DeepSeek-V3 training
- Implemented in VeOmni `rms_norm("standard", "triton")`

# Unfused PyTorch backward costs 16–31x the RMSNorm forward pass
%% beat: stakes
%% big: 16–31x
%% sub: backward-to-forward cost in VeOmni batch-invariant RMSNorm on H100
%% source: ByteDance-Seed/VeOmni PR #958 (H100-SXM-80GB, bf16)

# One program per row keeps reductions bitwise identical across splits
%% beat: background
![Whole batch (8 rows) vs split chunks (3 + 5 rows): one CTA per row preserves torch.equal](figures/d2_02_bg_invariant.png){full}
> Each Triton program owns one full row `[0..H-1]`, making outputs invariant to batch chunking
<!-- notes: 这是 VeOmni 实现批无关确定性 RMSNorm 的核心约束。无论输入是整批 8 行，还是拆分成 3 行加 5 行两个微批次，每个 Triton 程序都独立负责整行从 0 到 H-1 的归一化归约。只要单行的循环顺序、线程束数量和浮点累加树只取决于隐藏维 H 而与总行数无关，前向输出和输入梯度就能保证逐位完全一致。 -->

# Three H100 shapes test short-seq RL, DeepSeek-V3, and the reg cliff
%% beat: background
![Running example: X_short (4,128,4096), X_dsv3 (8,1024,7168), and X_wide (4,512,16384)](figures/d2_03_toy_shapes.png){full}
<!-- notes: 本讲沿用来自 PR #958 与 DeepSeek-V3 场景的三个典型形状。左侧 X_short 是短序列强化学习阶段常见的 4x128x4096，共 512 行，极易受启动延迟制约。中间 X_dsv3 对应 DeepSeek-V3 主力隐层 7168 维，取 2 的幂次块宽为 8192。右侧 X_wide 是 16384 维边界测试，用于检验 SM 寄存器溢出悬崖。 -->

# Suitor 1: Batch-tuned autotuning breaks bitwise batch invariance
%% beat: suitor
![Batch-tuned kernel uses different warps for N=8 vs N=3, breaking torch.equal](figures/d2_04_suitor_autotune.png){right 55%}
- Varying `num_warps` or tile split by row count `N` alters fp32 trees
- Chunk `(3, 5)` diverges from full batch `8`
- Fails `torch.equal(y_full, cat(ys))` determinism checks
<!-- notes: 第一个常见优化思路是根据行数 N 动态调整 Triton 的 num_warps 或把单行拆给多个 CTA 并行归约。但看右侧红色框：当整批 N=8 使用 16 个 warp，而拆分后的 N=3 块切换到 4 个 warp 时，片上浮点加法的归约树拓扑立刻改变，导致微小舍入差异，从而彻底破坏逐位相等的批无关性。 -->

# Suitor 2: Streaming 2-pass Triton fwd + PyTorch bwd stalls training
%% beat: suitor
![Baseline 2-pass BLOCK_SIZE=1024 forward plus ~10-kernel PyTorch autograd backward](figures/d2_05_suitor_baseline.png){right 55%}
- Forward loops `BLOCK_SIZE=1024`, reading `x` twice from HBM
- Backward runs `~10` PyTorch kernels with `~6` `[N, H]` fp32 buffers
- Short-seq runs become launch-bound and HBM-bound (`16–31x` fwd)
<!-- notes: 第二个方案就是 VeOmni 原有的基线实现。前向采用固定 BLOCK_SIZE=1024 的双遍循环，每行都要从 HBM 重复读取两遍输入数据。更严重的是反向传播直接退回纯 PyTorch 实现，在算子内触发约 10 次独立核函数启动并分配约 6 个全尺寸 fp32 中间张量，使得反向耗时高达前向的 16 到 31 倍。 -->

# Villain: Two-pass HBM streaming plus 10-launch PyTorch backward
%% beat: villain
![Villain: 2-pass forward reads x twice; PyTorch backward launches ~10 kernels with ~6 fp32 temps](figures/d2_06_villain.png){full}
> Neither Triton nor determinism is slow: ==unfused 10-kernel backward== creates the `16–31x` wall
<!-- notes: 拆解根因可以看到，瓶颈并不在批无关性本身，而在前向双遍读取与反向完全未融合。反向阶段在 Python 侧依次执行转置、求平方、均值、倒数平方根、乘法与均值归约等十余个离散算子，不仅在 X_short 这类小批短序列下暴露巨大的核启动开销，还在 X_dsv3 等大张量上造成多次不必要的 fp32 全局显存往返读写。 -->

# Register cliff vs 16–31x backward overhead leaves no naive middle
%% beat: dark
![Dark moment: (a) H=16384 hits 65536-reg SM cliff (b) streaming 2-pass + torch bwd pays 16-31x](figures/d2_07_dark.png){full}
<!-- notes: 这将设计推入两难境地。看左图面板 a，如果盲目把单遍全行寄存器驻留推广到 16384 等超大隐层，512 线程乘每线程 128 个寄存器就会撞上 65536 的 SM 寄存器上限导致溢出，而按批调优又破坏确定性。看右图面板 b，保守退回 1024 分块与 PyTorch 反向，则继续承受 16 到 31 倍的反向拖累。 -->

# Forward-only can lose (0.6–0.9x), but fused step jumps 1.3–4.4x
%% beat: observation
![Forward-only (0.6-0.9x small B/S) vs full training step speedup (1.3-4.4x short-seq) on H100](figures/d2_chart_fwd_vs_step.png){right 60%}
- Forward-only trades second HBM read for wider `BLOCK` (`0.6–0.9x` small `B/S`)
- Pulls ahead to `~1.3x` once rows and `H` grow large enough
- Fused backward drives the real training-step win (`1.3–4.4x` short-seq)
<!-- notes: 这组 H100 实测数据揭示了关键权衡。看前两根柱子，如果只看前向，小批短序列下单遍宽块虽然省掉一次 HBM 读取，却因更高寄存器占用降低并发，耗时反而在 0.6 到 0.9 倍之间，直到大行数才升至 1.3 倍。但看右侧三根训练步柱子，一旦把 10 核反向融合成单核，短序列全步立马提速 1.3 到 4.4 倍。 -->

# Insight: Key `BLOCK` and `num_warps` on `H <= 8192`, fuse bwd per-row
%% beat: insight
![Existing 2-pass + PyTorch bwd vs Ours block-keyed single-pass fwd and fused per-row bwd](figures/d2_08_insight.png){full}
> ==Block-keyed register-resident RMSNorm== covers `H <= 8192` and fuses backward per row
<!-- notes: 结合两项发现得到核心洞察。所有主流大语言模型如 4096 和 DeepSeek-V3 的 7168 维都落在 8192 以内，完全避开 16384 的寄存器悬崖；同时只要把 BLOCK 与 num_warps 严格绑定为隐层维度的纯函数，就能在不碰批次大小的前提下实现单遍加载，并把反向全部融合进单行 Triton 内核，仅保留与原实现完全等价的 prod.sum(0) 计算权重梯度。 -->

# Three challenges to fuse deterministic RMSNorm safely
%% beat: challenges
- ❶ Eliminate redundant HBM reads in forward → ==Single-Pass Register Fwd==
- ❷ Collapse 10 PyTorch backward launches & 6 fp32 buffers → ==Fused Per-Row Bwd==
- ❸ Guarantee batch invariance, reg-cliff safety, and `create_graph` → ==Block-Only & Cap Guards==

# VeOmni deterministic RMSNorm spans guards, single-pass fwd, and fused bwd
%% beat: overview
![Overview: invariance/cap guards -> _rms_norm_kernel_single_pass -> _rms_norm_bwd_kernel + prod.sum(0)](figures/d2_09_overview.png){full}
<!-- notes: 这是合并后的 veomni/ops/kernels/rms_norm/standard/triton.py 完整流水线。最左侧 ❸ 守卫先校验 n_cols <= 8192 且未开启高阶求导，并由块大小查表决定 warp 数。中间 ❶ 单遍前向核函数把整行读入寄存器完成归一化，仅保存输入 x 与权重 w。右侧 ❷ 单遍反向核函数同时写出 grad_input 与中间乘积 prod，最后通过确定性归约得到 grad_weight。 -->

# ❶ Streaming `BLOCK_SIZE=1024` reads `X_dsv3` twice from HBM
%% beat: quest
![Quest 1 problem: BLOCK_SIZE=1024 runs two Python loops over 7168 cols, reading x twice from HBM](figures/d2_10_q1_problem.png){full}
<!-- notes: 回到运行示例看挑战一。对于 7168 维的 X_dsv3，旧前向核函数写死 BLOCK_SIZE=1024，必须分 7 轮循环先算全行平方和，求得逆均方根后，再重新执行 7 轮循环把 x 和 w 从 HBM 读出来做归一化写回，导致输入张量被完整搬运两次。 -->

# ❶ `_rms_norm_kernel_single_pass` loads, reduces, and scales in registers
%% beat: mechanism
![Single-pass fwd step 1: HBM row x and weight w sized by BLOCK = next_pow2(H)](figures/d2_11_q1_mech_s1.png){full}
--
![Single-pass fwd step 2: load row once into fp32 registers, reduce sum_sq, compute inv_rms](figures/d2_11_q1_mech_s2.png){full}
--
![Single-pass fwd step 3: store normalized output once to HBM with no rstd buffer](figures/d2_11_q1_mech_s3.png){full}
> `BLOCK_SIZE = triton.next_power_of_2(n_cols)` keeps the entire row in registers for `H <= 8192`
<!-- notes: 逐步看单遍前向机制。第一步按 next_power_of_2 确定块宽，X_short 取 4096、X_dsv3 取 8192，并用列掩码屏蔽越界位。第二步蓝色部分展示核心计算：核函数仅执行一次 tl.load 将整行搬入 fp32 寄存器，原地完成 tl.sum 归约和 rsqrt。第三步绿色部分直接乘以权重并一次写回输出，且无需额外保存 rstd，前向仅保留 x 与 w 给反向复用。 -->

# ❷ PyTorch backward spawns ~10 launches and ~6 `[N, H]` fp32 buffers
%% beat: quest
![Quest 2 problem: PyTorch backward launches ~10 kernels and writes ~6 (N, H) fp32 tensors](figures/d2_12_q2_problem.png){full}
<!-- notes: 再看挑战二的反向瓶颈。为了保持前向状态轻量化，前向没有缓存 rstd，于是旧反向在 PyTorch Eager 中先将 x 转为 fp32，再连续调用 pow、mean、rsqrt 计算归一化向量，接着生成 prod、加权梯度 d、归约均值并算出输入梯度。这一连串约 10 次核启动和 6 份全尺寸 fp32 缓冲读写，构成了 16 到 31 倍的耗时黑洞。 -->

# ❷ `_rms_norm_bwd_kernel` fuses `dx` and `prod` in one row pass
%% beat: mechanism
![Fused bwd step 1: load x, grad_output, and weight once per row](figures/d2_13_q2_mech_s1.png){full}
--
![Fused bwd step 2: recompute inv_rms in registers, store prod and grad_input in one kernel](figures/d2_13_q2_mech_s2.png){full}
--
![Fused bwd step 3: reduce prod.sum(0).to(w.dtype) over exact original domain](figures/d2_13_q2_mech_s3.png){full}
> One fused kernel replaces ~10 launches; `prod.sum(0)` preserves the exact `grad_weight` reduction domain
<!-- notes: 第一步每行程序一次性加载 x、上游梯度 go 和权重 w。第二步蓝色部分展示融合反向核函数：在寄存器内重算 inv_rms 与 normed，直接算出 grad_input 写回，同时将中间乘积 prod = go * normed 写入 fp32 缓冲区，零外部临时张量分配。第三步绿色部分在核外执行 prod.sum(0) 并转换精度，既保留单行批无关性，又使权重梯度归约域与原实现完全一致。 -->

# ❸ Batch-varying warps, `H > 8192`, and `create_graph=True` break safety
%% beat: quest
![Quest 3 problem: H=16384 register cliff, create_graph=True non-differentiability, and batch-dependent warps](figures/d2_14_q3_problem.png){full}
<!-- notes: 挑战三聚焦三大工程护栏。第一，当隐层宽如 X_wide 达到 16384 时，512 线程每线程 128 寄存器会触及 SM 65536 寄存器上限导致严重溢出。第二，当训练调用二阶求导 create_graph=True 时，手写 Triton 核函数不可微，必须回退 PyTorch。第三，任何依赖行数 N 的 warp 启发式都会破坏批无关性。 -->

# ❸ Block-only `_num_warps_for` and `MAX_FUSED_COLS=8192` guard execution
%% beat: mechanism
![Guard step 1: _num_warps_for maps BLOCK<=2048/4096/8192 to 4/8/16 warps](figures/d2_15_q3_mech_s1.png){full}
--
![Guard step 2: MAX_FUSED_COLS=8192 and not is_grad_enabled route edge cases to safe fallback](figures/d2_15_q3_mech_s2.png){full}
> `MAX_FUSED_COLS = 8192` covers DeepSeek-V3 (`7168`) while staying clear of the `16384` register cliff
<!-- notes: 第一步展示严格与批次解耦的 _num_warps_for 函数：只按 BLOCK 大小分别映射为 4、8、16 个 warp，因此 X_short 恒用 8 warp，X_dsv3 恒用 16 warp，拆分批次也纹丝不变。第二步展示安全分发门：主干代码将 MAX_FUSED_COLS 设为 8192 覆盖 DeepSeek-V3 并拦截 X_wide 退回双遍循环，同时在检测到高阶求导开启时自动切换可微 PyTorch 反向。 -->

# Putting it together across `X_short`, `X_dsv3`, and `X_wide`
%% beat: together
![End-to-end routing of X_short, X_dsv3, and X_wide through VeOmni RMSNorm](figures/d2_16_together.png){full}
<!-- notes: 合起来看三个典型形状的端到端流转。X_short 和 X_dsv3 均通过 8192 上限校验，分别以 4096 和 8192 块宽执行单遍前向，再进入单核融合反向并保证切分前后逐位一致。而超宽的 X_wide 被安全上限拦截，平稳回退到双遍 1024 分块与可微 PyTorch 路径，彻底规避寄存器溢出。 -->

# Evaluation: H100-SXM-80GB sweep across short-seq and DeepSeek-V3
%% beat: setup
- **Hardware & stack**: H100-SXM-80GB (`sm_90`), `torch 2.9.1+cu129`, `triton 3.5.1`, `bf16`
- **Sweep**: `hidden in {4096, 7168, 8192, 16384}`, `batch in {1, 2, 4, 8}`, `seqlen 64–1024` vs 2-pass + PyTorch bwd
- **Q1** Training step speedup · **Q2** Fwd-only vs bwd breakdown · **Q3** Correctness, determinism & boundaries

# Training step speeds up 1.3–4.4x in short-seq and 5.64x at `H=7168`
%% beat: result
![H100 training step speedup across short-seq (S=100-200) and DeepSeek-V3 H=7168 shapes](figures/d2_chart_step.png){right 60%}
- Short-seq (`100–200`): `1.3–1.6x` (`B=1`), `1.3–2.8x` (`B=4`), `1.2–4.4x` (`B=8`)
- `H=7168` (`B=4, S=512`): **3.47x** step speedup
- `H=7168` (`B=8, S=1024`): **5.64x** step speedup
> Fused per-row backward scales cleanly with both row count (`B*S`) and hidden dim `H`

# Breakdown: backward fusion overcomes small-batch forward tradeoff
%% beat: breakdown
![(a) Baseline bwd=16-31x fwd cost vs (b) peak fused step speedups including pre-cap H=16384](figures/d2_chart_fwd_bwd.png){right 60%}
- Baseline PyTorch backward costs `16–31x` the forward pass
- Fused backward cuts launch + `[N,H]` fp32 overhead (`~0.6–0.9x` small fwd -> `~1.3x` large fwd)
- PR sweep recorded **5.94x** at `H=16384, B=8, S=512` before `MAX_FUSED_COLS` was capped at `8192`

# Parity, bitwise determinism, and the `MAX_FUSED_COLS=8192` boundary
%% beat: overhead
- **Determinism & parity**: bitwise `torch.equal` on `(3, 5)` splits; `<= 1 BF16 ULP` (`dx <= 3.125e-2`, `dw <= 7.8e-3`)
- **Boundary**: merged `triton.py` caps `MAX_FUSED_COLS=8192`; `H>8192` and `create_graph=True` fall back
- **Not disclosed**: per-cell `us` latency, SM90 vs SM100, end-to-end transformer step %

# Summary
%% beat: summary
- 2-pass Triton fwd + 10-kernel PyTorch bwd cost `16–31x` fwd on deterministic RMSNorm
- ==Block-keyed register-resident RMSNorm==: ❶ single-pass fwd, ❷ fused bwd + `prod.sum(0)`, ❸ `num_warps(BLOCK)` & `MAX_FUSED_COLS=8192`
- Result: **1.3–4.4x** short-seq (`100–200`), **3.47x / 5.64x** on `H=7168`, bitwise batch-invariant on H100
- `github.com/ByteDance-Seed/VeOmni/pull/958` · Thanks! Questions?
%% qr: https://github.com/ByteDance-Seed/VeOmni/pull/958
