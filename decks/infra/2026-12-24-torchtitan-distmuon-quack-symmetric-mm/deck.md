---
title: "Shape-and-Batch-Gated QuACK Symmetric GEMM for DistMuon"
authors: "Pretraining Infra Survey (Source: TorchTitan PR #4781)"
affiliations: "PyTorch TorchTitan · Kimi K3 · SM10x Blackwell"
venue: "Industrial Pretraining Infra Landscape (2026)"
url: "github.com/pytorch/torchtitan/pull/4781"
theme: light
font: FreeSans
accent: "#1F4E79"
problem: "#C00000"
good: "#2E7D32"
page_numbers: true
minutes: 12
---

<!-- story:
plot: P2 unnoticed fact (+ P4 old dream, new substrate: QuACK symmetric GEMM unlocked for Kimi K3 DistMuon on SM10x)
mcguffin: "shape-and-batch-gated symmetric Newton-Schulz"
villain: stock compiler heuristics blind to batched expert shapes (3072x3584), transposed tall views, and BF16 rounding
bar: preserve Muon convergence (<=2% relative diff, 500-step loss parity) while accelerating DistMuon on SM10x
pain: 425 ms DistMuon step on 2xGB300 (361-381 ms on Kimi K3) with stock Inductor heuristic giving ~1.0x
suitors: general baddbmm (dies: computes redundant upper triangle, 361-381 ms), stock Inductor gate rows>=4096 & contig (dies: ~1.0x on K3, rejects routed experts 3072x3584 and tall views)
dark: lowering the gate hurts small shapes (0.62x at 2048 B=1), while keeping it gives ~1.0x on K3
turn: GB300 sweep shows 3072x3584 flips to 1.22-1.25x at batch >= 8, while 4096+ wins 1.12-1.37x at any batch (measured in PR #4781)
tags: ❶ Gate by shape, batch, and SM10x  ❷ Materialize tall transposes after gating  ❸ Fold scaling into final baddbmm
release: DistMuon step 425 -> 344 ms (1.235x) and +7% end-to-end tok/s on 2xGB300; 1.225x / 1.219x on Kimi K3 PP0 / PP4
url: https://github.com/pytorch/torchtitan/pull/4781
-->

# DistMuon orthogonalizes Kimi K3 updates with Newton-Schulz
%% beat: hook
![DistMuon pipeline: gather shards, run 5-step Newton-Schulz, scatter updates](figures/d1_01_hook_ns.png){right 55%}
- FlexShard `DistMuon` gathers shards per bucket
- Runs 5 Newton-Schulz (NS) steps per matrix
- Powers Kimi K3 pretraining on Blackwell

# Stock symmetric GEMM yields ~1.0x speedup on Kimi K3
%% beat: stakes
%% big: ~1.0x
%% sub: on Kimi K3 DistMuon (425 ms step on 2xGB300; 361-381 ms compute on K3)
%% source: TorchTitan PR #4781 (Kimi K3 GB300 measurements)

# Two of three NS GEMMs produce symmetric Gram matrices
%% beat: background
![One Newton-Schulz step: G = X*X^T and G^2 are symmetric M x M](figures/d1_02_bg_ns_loop.png){full}
> `G = X * X^T` and `G^2` are symmetric `[M, M]`; only `U * X` is general
<!-- notes: 这是 DistMuon 中单步 Newton-Schulz 迭代的运行过程。系统共执行 5 步迭代，每步包含三次矩阵乘：首先计算宽矩阵 X 的 Gram 矩阵 G = X * X^T，接着计算平方项 G^2 以构造五次多项式更新量 b*G + c*G^2，最后通过一般矩阵乘 baddbmm 更新 X。可以看到前两次乘法输出的都是完全对称的 M x M 矩阵，理论上只需计算下三角即可。 -->

# Kimi K3 DistMuon mixes expert batches and tall dense weights
%% beat: background
![Running example: E_batch (14,2,3072,3584), W_tall (4608,4096), W_small (2048,4096)](figures/d1_03_toy_shapes.png){full}
<!-- notes: 全篇演示沿用这三个来自 Kimi K3 与单元测试的典型张量。左侧 E_batch 是路由专家批处理，维度 (14, 2, 3072, 3584)，每次调用包含 28 个矩阵，占据了 K3 的主要计算时间。中间 W_tall 是高瘦矩阵 (4608, 4096)，迭代前会先转置成宽视图 (4096, 4608)。右侧 W_small 是小矩阵 (2048, 4096)，用于检验小算子回退保护。 -->

# General baddbmm computes the redundant upper triangle every step
%% beat: suitor
![General baddbmm computes both triangles, paying 2x Gram FLOPs](figures/d1_04_suitor_baddbmm.png){right 55%}
- PyTorch `baddbmm` ignores Gram symmetry
- Pays !!2x Gram FLOPs!! across all 5 NS steps
- Baseline K3 DistMuon: `361–381 ms` compute
<!-- notes: 第一个基线方案是直接使用 PyTorch 的通用 baddbmm 计算 G 和 G^2。图中斜线阴影标出的上三角区域其实与下三角完全对称，但通用 GEMM 仍然把整个 M x M 矩阵完整算了一遍，等于每步付出双倍的 Gram 计算量。在 Kimi K3 的 GB300 单卡基准上，这导致 PP0 和 PP4 阶段的纯计算耗时分别达到 361 毫秒和 381 毫秒。 -->

# Stock Inductor heuristic rejects K3 experts and tall views
%% beat: suitor
![Stock Inductor gate (rows>=4096 and contiguous) rejects E_batch and W_tall](figures/d1_05_suitor_inductor.png){right 55%}
- Requires `rows >= 4096` and contiguous input
- Rejects `E_batch` (`3072 < 4096`)
- Rejects `W_tall` (non-contiguous transposed view)
<!-- notes: 第二个方案是直接照搬 PyTorch Inductor 自带的 quack_symmetric_mm 启发式阈值，它要求矩阵短边至少 4096 且内存连续。在我们的运行示例上，E_batch 的行数是 3072 直接被拒，而 W_tall 因为转置后步幅变成非连续也被拒。结果 K3 几乎所有专家和部分稠密层都走回退路径，整体加速比只有约 1.0x。 -->

# Blind shape-and-layout gating misses Kimi K3's dominant tensors
%% beat: villain
![Villain: stock gate filters out E_batch and W_tall into general baddbmm](figures/d1_06_villain_gate.png){full}
> Neither CuTeDSL nor kernel speed is missing: ==static gating== blocks K3's real shapes
<!-- notes: 根因并不是内核不够快，而是编译器自带的静态准入条件盲目过滤了 Kimi K3 的核心张量。从左到右看：K3 把主导工作负载 E_batch 和转置后的 W_tall 送入调度门，却被 rows >= 4096 与连续性检查双双拦下，迫使它们回到双倍 FLOPs 的 baddbmm，只留下少数超大稠密层能进入 QuACK 对称内核。 -->

# Lowering the gate breaks small shapes; keeping it stalls K3
%% beat: dark
![Dilemma: (a) lower gate -> 0.62x on 2048 B=1 (b) keep gate -> ~1.0x on K3](figures/d1_07_dark_dilemma.png){full}
<!-- notes: 这让我们陷入两难困境。看左图面板 a，如果简单放开行数阈值让所有张量都走 QuACK，小矩阵和单样本调用会因内核启动与切分开销严重退化，例如 2048 行 B=1 会跌到 0.62x。看右图面板 b，如果保守保留 4096 阈值，小矩阵安全了，但占比最大的 K3 路由专家全部落空，整体依然停在 1.0x。 -->

# GB300 sweep: 3072 rows flip at batch >= 8 (1.22–1.25x)
%% beat: observation
![GB300 shape-by-batch speedup sweep of QuACK symmetric Newton-Schulz](figures/d1_chart_sweep.png){right 60%}
- `4096+` rows win `1.12–1.37x` at every batch
- `3072` rows lose at `B=1` (`0.62x`)
- `3072` rows flip at `B >= 8` (`1.22–1.25x`)
<!-- notes: 这是 PR #4781 在 GB300 上实测的五步 Newton-Schulz 加速比扫描曲线。灰色虚线代表 2048 行小矩阵，在 B<=4 时明显慢于通用内核。蓝色实线就是 K3 专家的 3072 行形状：B=1 时只有 0.62x，但在批大小达到 8 和 16 时跃升至 1.22x 和 1.25x，完美覆盖了每卡 28 个专家的 K3 批处理。 -->

# Insight: gate by shape and batch, materialize after gating
%% beat: insight
![Existing stock gate vs Ours shape-and-batch gate routing E_batch and W_tall](figures/d1_08_insight.png){full}
> ==Shape-and-batch-gated symmetric NS== unlocks `E_batch` & `W_tall`, protects `W_small`
<!-- notes: 基于这一实测拐点，核心洞察水到渠成。左侧旧门控只看单矩阵行数和原始连续性，把 E_batch 和 W_tall 全部挡在门外。右侧新门控改为同时检查行数与批大小，只在通过准入后才对转置矩阵做连续拷贝，并在最后一步折叠系数缩放，从而安全放行 K3 专家与高矩阵。 -->

# Three challenges to deploy QuACK safely in DistMuon
%% beat: challenges
- ❶ Reject slow shapes and non-SM10x arithmetic → ==Shape+Batch Gate==
- ❷ Accept transposed tall views and 4D batches → ==Post-Gate Layout Prep==
- ❸ Avoid extra BF16 rounding and `c == 0` crashes → ==Folded baddbmm Loop==

# DistMuon's three-stage symmetric Newton-Schulz pipeline
%% beat: overview
![Overview: 1 Shape+Batch Gate -> 2 Prep Layout -> 3 Folded QuACK NS Loop](figures/d1_09_overview.png){full}
<!-- notes: 这是改造后 _zeropower_via_newtonschulz 的完整架构。输入更新张量 X 若为高瘦形状先做视图转置，随后进入门控阶段 1：检验 SM10x 架构、CuTe 可用性、行列 8 对齐、形状与批阈值以及全步 c 非零；未通过者走原路径保持逐位一致，通过者进入阶段 2 整理内存，再进入阶段 3 的折叠 QuACK 迭代环。 -->

# ❶ Row-only threshold drops all 28 K3 expert matrices
%% beat: quest
![Quest 1 problem: E_batch (14,2,3072,3584) has 3072 rows < 4096 and fails row-only gate](figures/d1_10_q1_problem.png){full}
<!-- notes: 回到运行示例看挑战一。E_batch 的最后两维是 3072 乘 3584，虽然单次调用把 14 层专家的两组权重合并为 28 个矩阵，总计算量很大，但因为 3072 小于 4096，只看单矩阵行数的门控直接拒绝了整个批次，使 K3 专家层完全吃不到对称矩阵乘红利。 -->

# ❶ Strawman: unconditional QuACK regresses small shapes and math
%% beat: strawman
![Strawman: unconditional QuACK drops W_small to 0.62x and triggers silent fallback](figures/d1_11_q1_straw.png){full}
<!-- notes: 如果图省事去掉门控直接全部调用 QuACK，会出现两个问题。第一，W_small 或单批次 3072 矩阵在 GB300 上会跌到 0.62x，反而拖慢训练；第二，PyTorch 内部接口在非 SM10x 或非 CuTe 环境下会静默回退到不同数值归约顺序的普通乘法，破坏跨硬件的预期语义。 -->

# ❶ `_use_quack_symmetric_mm` gates by SM10x, alignment, rows, and batch
%% beat: mechanism
![Gate build step 1: toy inputs](figures/d1_12_q1_mech_s1.png){full}
--
![Gate build step 2: hardware and alignment check](figures/d1_12_q1_mech_s2.png){full}
--
![Gate build step 3: shape and batch routing](figures/d1_12_q1_mech_s3.png){full}
> `rows >= 4096` OR (`rows >= 3072` AND `prod(batch) >= 8`) on SM10x
<!-- notes: 逐步看阶段 1 门控的构建过程。第一步展示三个典型输入。第二步蓝框是硬件与对齐守卫：必须是非 ROCm 的 CUDA SM10x 设备、CuTe DSL 可用且行列均可被 8 整除。第三步是核心形批分流：若行数不少于 4096 无条件放行，若行数不少于 3072 且批乘积至少为 8 也放行，于是 E_batch 和 W_tall 进入 QuACK，W_small 留在 baddbmm。 -->

# ❷ Transposing tall weights produces a non-contiguous view
%% beat: quest
![Quest 2 problem: W_tall (4608,4096) transposed to (4096,4608) has stride (1,4608)](figures/d1_13_q2_problem.png){full}
<!-- notes: 看挑战二的高瘦矩阵 W_tall。它的原始形状是 4608 乘 4096，因为行数大于列数，Newton-Schulz 在入口处会将其转置成宽矩阵视图 (4096, 4608)。这一转置只是修改步幅为 (1, 4608)，并没有重排显存。QuACK 内核要求连续宽矩阵输入，若直接检查连续性，所有高瘦矩阵都会被误杀。 -->

# ❷ Materialize `.contiguous()` post-gate and flatten 4D batches
%% beat: mechanism
![Layout prep step 1: non-contiguous W_tall and 4D E_batch](figures/d1_14_q2_mech_s1.png){full}
--
![Layout prep step 2: post-gate .contiguous() and reshape(-1,M,K)](figures/d1_14_q2_mech_s2.png){full}
> Copy happens only after the gate accepts, leaving rejected shapes zero-overhead
<!-- notes: 第一步展示刚通过门控但尚未整理的 W_tall 转置视图与 4D E_batch 张量。第二步蓝色框展示后置布局整理：仅在确认门控返回 True 且全步系数 c 非零后，才对 W_tall 执行一次 contiguous 拷贝，避免对被拒绝的小矩阵浪费显存带宽；同时用 reshape(-1, M, K) 将 (14, 2, 3072, 3584) 展平为 28 批标准 3D 张量送入内核。 -->

# ❸ Naive QuACK polynomial adds an extra BF16 rounding
%% beat: quest
![Quest 3 problem: naive QuACK rounds G^2 to BF16 before b*G + c*G^2, raising error to 1.4%](figures/d1_15_q3_problem.png){full}
<!-- notes: 再看挑战三的数值精度陷阱。基线 torch.addmm 会在 FP32 累加器里一次完成 b*G + c*G^2 再舍入回 BF16，相对 FP32 参考误差为 0.8%。而 QuACK 对称乘直接返回已经舍入成 BF16 的 G^2；如果按常规写成 b*G + c*G^2，c*G^2 会先舍入再相加，多出一次 BF16 舍入，使误差飙升到 1.4%。 -->

# ❸ Factor `c` out and fold it into the final `baddbmm`
%% beat: mechanism
![Precision step 1: naive three-round BF16 polynomial](figures/d1_16_q3_mech_s1.png){full}
--
![Precision step 2: scale G by b/c and fold alpha=c into baddbmm](figures/d1_16_q3_mech_s2.png){full}
> Saves one BF16 rounding (`0.9%` error vs `0.8%` baseline, down from `1.4%`)
<!-- notes: 第一步是未优化的三次舍入方案。第二步展示了 PR #4781 的代数重排：先用 QuACK 算出 G，再计算 quack(G).add_(G, alpha=b/c)，把乘以 c 的缩放因子提出来，交给最后一步 torch.baddbmm(X, U, X, beta=a, alpha=c) 在累加器中直接完成。这要求门控保证每步 c != 0，最终把误差从 1.4% 压回 0.9%。 -->

# Putting it together on Kimi K3's three matrix classes
%% beat: together
![End-to-end routing of E_batch, W_tall, and W_small through DistMuon NS](figures/d1_17_together.png){full}
<!-- notes: 把三个机制合在一起看运行示例的端到端流向。第一行 E_batch 通过形批门控，展平为 28 批进入折叠 QuACK 循环；第二行 W_tall 通过 4096 门控后仅做一次连续拷贝，算完再转置回原布局；第三行 W_small 或 c==0 的配置被门控安全拦截，零开销走原 PyTorch 路径。 -->

# Evaluation: DistMuon speed and convergence on GB300
%% beat: setup
- **Production K3 (compute-only)**: `kimi_k3_dist_moe_mxfp8_gb200_512` (PP8×FSDP64×EP64, fake PG on 1×GB300)
- **2×GB300 training**: 9-layer K3 (dim 7168, 16 experts, FSDP2/EP2, C4, 500 steps)
- **Q1** K3 speedup · **Q2** Gram vs NS breakdown · **Q3** Loss parity & limits

# Up to 1.235x faster DistMuon step and +7% throughput
%% beat: result
![DistMuon step time on GB300: K3 PP0 1.225x, K3 PP4 1.219x, 2xGB300 1.235x](figures/d1_chart_e2e.png){right 60%}
- ❶+❷+❸ cut 2×GB300 DistMuon `425 → 344 ms` (`1.235x`)
- End-to-end training throughput: **+7% tokens/s**
- K3 PP0 `361 → 295 ms` (`23/87` calls), PP4 `381 → 313 ms` (`25/87`)
> Fake-PG runs exclude DistMuon redistribution traffic; CUDA graphs replay bitwise identically

# Breakdown: QuACK Gram gains 1.65–2.02x; full NS gains 1.34–1.52x
%% beat: breakdown
![SM90 Gram vs full single-step NS speedups across Kimi K3 shapes](figures/d1_chart_gram_ns.png){right 60%}
- ❶ Unlocks `(14, 2, 3072, 3584)` routed experts
- ❷ Unlocks dense `(7168, 33792)` & `(7168, 12288)`
- Gram speedup `1.65–2.02x` translates to `1.34–1.52x` per NS step
> `baddbmm` (`U * X`, 1/3 of GEMMs) caps full-step gain below Gram's 2x ceiling

# 500-step loss matches baseline; SM10x and API boundaries remain
%% beat: overhead
![500-step C4 loss curve on 2xGB300: kernel off vs QuACK SymMM on](figures/d1_chart_loss.png){right 60%}
- Loss delta `|Δ| ≤ 0.0070` over 500 steps (`0.9%` vs `0.8%` FP32 err)
- **Limits**: SM10x-only (`capability == 10`), `rows, cols % 8 == 0`
- Private Inductor API (`pytorch#201396`)

# Summary
%% beat: summary
- Stock Inductor heuristic missed K3 experts (`3072×3584`) & tall views (`~1.0x`)
- ==Shape-and-batch-gated symmetric NS==: ❶ gate (`B>=8` @ `3072`), ❷ post-gate `.contiguous()`, ❸ folded `baddbmm`
- Result: **1.235x** DistMuon step (`425 → 344 ms`), **+7% tok/s** on 2×GB300; **1.225x / 1.219x** on K3
- `github.com/pytorch/torchtitan/pull/4781` · Thanks! Questions?
%% qr: https://github.com/pytorch/torchtitan/pull/4781
