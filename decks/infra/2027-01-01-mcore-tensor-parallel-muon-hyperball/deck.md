---
title: "Tensor-Parallel Muon Hyperball Optimizers in Megatron-Core"
authors: "Pretraining Infra Survey (Source: NVIDIA/Megatron-LM PR #6422)"
affiliations: "Megatron-Core · Emerging Optimizers · TensorParallelMuonH / MuonHT"
venue: "Industrial Pretraining Infra Landscape (2026)"
url: "github.com/NVIDIA/Megatron-LM/pull/6422"
theme: light
font: FreeSans
accent: "#1F4E79"
problem: "#C00000"
good: "#2E7D32"
page_numbers: true
minutes: 10
---

<!-- story:
plot: P1 indictment (weight decay drifts norms; local shard norms break TP/GTP equivalence) + P4 old dream, new substrate (Frobenius-sphere Hyperball MuonH/MuonHT across Megatron 2D TP x GTP-remat shards with zero checkpoint scalars)
mcguffin: "shard-exact Hyperball retraction"
villain: Cartesian TP x GTP-remat sharding, GTP row padding, and DP replication split a single logical matrix norm across ranks while persistent radius state breaks model-only restores
bar: enforce exact logical Frobenius-sphere constraints (MuonH and MuonHT) across TP, expert-TP, and GTP-remat shards without per-step host syncs or checkpoint schema changes
pain: local shard norms diverge across TP x GTP topologies and leak GTP padding rows; end-to-end GPU throughput and convergence curves are not measured yet in PR #6422
suitors: decoupled weight decay in TensorParallelMuon (dies: allows weight norms to drift instead of fixing radius R), local per-rank Frobenius normalization (dies: breaks TP/GTP equivalence, counts padding, and double-counts DP replicas), persistent radius tensors in optimizer state (dies: adds DCP scalar entries and goes stale on model-only restore)
dark: enforcing a global Frobenius sphere across 2D sharded weights looks impossible without full-matrix all-gathers, extra checkpoint scalars, or per-step .item() host syncs
turn: inner products of disjoint shards sum via one FP32 scalar reduction over unique (tp, gtp_remat) groups and weights self-encode their radius R for lazy zero-state reconstruction (18 test specs pass; GPU throughput/loss not measured yet)
tags: ❶ Shard-exact FP32 logical norm & tangent inner product  ❷ Zero-sync pre/post Hyperball update & MuonHT gradient restore  ❸ Ephemeral radius cache & explicit ProcessGroupCollection lifecycle
release: 18 unit & 4-rank Gloo TP/GTP sharding specs verified with bit-exact replay determinism; GPU throughput and training loss curves not measured yet in PR #6422
url: https://github.com/NVIDIA/Megatron-LM/pull/6422
-->

# Muon Hyperball constrains matrix norms—sharding breaks naive norms
%% beat: hook
![Muon Hyperball logical sphere vs TP x GTP sharded matrices with padding](figures/m2_01_hook.png){right 55%}
- `MuonH` and `MuonHT` replace weight decay with sphere radius `R`
- Megatron shards 2D matrices across `tp`, `expt_tp`, and `gtp_remat`
- !!Local shard norms diverge and count GTP padding rows!!
<!-- notes: Muon Hyperball（MuonH 与 MuonHT）用固定的 Frobenius 球半径 R 取代传统权重衰减，在每步更新后将权重拉回半径为 R 的超球面。但在 Megatron-Core 中，同一个逻辑二维矩阵往往沿 TP、专家 TP 与 GTP-remat 交错切分并附带尾行填充。直接按卡内分片求范数不仅破坏多卡等价性，还会把填充零行和 DP 副本全部算错。 -->

# Zero host syncs or extra checkpoint scalars; training throughput unmeasured
%% beat: stakes
%% big: 0
%% sub: per-step .item() host syncs & DCP radius scalars added; GPU throughput & loss convergence NOT measured yet in PR #6422
%% source: NVIDIA/Megatron-LM PR #6422 (commit c9d5410, Emerging Optimizers v0.5.0; CPU/Gloo verified, CUDA CI)
<!-- notes: PR #6422 的系统设计目标是做到每步 0 次主机同步（.item()）且不在分布式检查点里增加任何标量半径条目。需要坦诚说明的是，该 PR 尚未披露大规模 GPU 训练吞吐或收敛损失曲线，目前验证覆盖 18 项本地 CPU/Gloo 确定性单测及 CI CUDA 测试。 -->

# Running example: 6x4 matrix sharded across TP=2 and GTP=2
%% beat: background
![Running Toy: 6x4 logical weight W sharded over TP=2 x GTP=2 with pad_length=2 and DP=2](figures/m2_02_bg_toy.png){full}
<!-- notes: 这是全篇沿用的运行示例：一个 6 行 4 列的二维逻辑权重矩阵 W，在 TP=2 和 GTP-remat=2 上切分成四个分片 (g0, t0)..(g1, t1)。其中底部 g1 分片只有 2 行有效权重，却带了 pad_length=2 的填充行；同时外部还有一份完全相同的 DP Replica 1 副本。我们的所有范数、切空间投影与半径管理都围绕这个 4 分片玩具矩阵展开。 -->

# Baseline TensorParallelMuon runs momentum and NS without norm control
%% beat: background
![Baseline TensorParallelMuon pipeline allows Frobenius norm ||W||_F to drift](figures/m2_03_bg_baseline.png){full}
<!-- notes: 先看基线 TensorParallelMuon 的更新流：原始梯度 G 直接进入动量累加与 Newton-Schulz 正交化得到更新矩阵 U_t，随后通过常规解耦权重衰减更新权重 W。整个链路既没有逻辑全局范数工具，也没有在正交化前把原始梯度投影到超球面切空间，因此无法把权重严格约束在固定半径 R 的球面上。 -->

# Suitor 1: local shard norms diverge across TP and GTP splits
%% beat: suitor
![Suitor 1: local shard normalization breaks TP/GTP invariance and includes padding](figures/m2_04_suitor_local.png){right 55%}
- Scaling each shard locally sets `||shard||_F = R`, not `||W||_F = R`
- `g1` shards include `pad_length` rows and skew scaling vs `g0`
- !!TP=2 x GTP=2 diverges from unsharded TP=1!!
<!-- notes: 第一个简单替代方案是各卡各自归一化本地分片。但就像图中 (g0, t0) 与 (g1, t0) 所示，每块分片分别缩放成 R 会让整个逻辑矩阵的全局范数变成根号 4 倍；更糟的是 g1 分片混入了 2 行填充，进一步扭曲缩放比例，彻底破坏不同并行度下的数值等价性。 -->

# Suitor 2: storing radii in optimizer state bloats checkpoints
%% beat: suitor
![Suitor 2: storing sampled radii in optimizer.state fails model-only restore](figures/m2_05_suitor_ckpt.png){right 55%}
- Saving `R_p` per matrix adds custom scalar state to distributed checkpoints
- Model-only restore (`perform_initialization=False`) leaves cached `R_p` stale
- !!Breaks distributed checkpoint resharding schemas!!
<!-- notes: 第二个思路是把随机采样出的半径 R_p 持久保存在优化器 state 字典里。但这样做不仅污染了分布式检查点（DCP）的张量 Schema、增加跨拓扑重切分复杂度，而且在只恢复模型权重而不恢复优化器状态时，旧的半径缓存会与新加载的模型权重脱节。 -->

# Villain: Cartesian sharding, padding, and replica axes split one norm
%% beat: villain
![Villain: Cartesian TP x GTP splits with padding, pre-NS tangent, and CPU-NCCL edge cases](figures/m2_06_villain.png){full}
> Neither `TensorParallelMuon` nor Hyperball math is broken: ==Cartesian shard splits and stateful caches== misalign distributed norms
<!-- notes: 问题的结构性反派既不是 Muon 正交化本身，也不是超球面数学公式，而是三层分布式系统摩擦：第一，逻辑矩阵被笛卡尔积切分在 TP、GTP 与填充行上，且 TE 还会在副本权重上错误打标 partition_dim；第二，MuonHT 需要在动量之前投影原始梯度却不能污染用户的 param.grad；第三，CPU 初始化分片和逐元素零范数校验极易引入跨设备报错或 .item() 同步卡顿。 -->

# Global norms seem to require full gathers, extra state, or syncs
%% beat: dark
![Dark dilemma: (a) full weight gather + DCP scalars vs (b) wrong local shard geometry](figures/m2_07_dark_dilemma.png){full}
<!-- notes: 这造成了看似矛盾的设计困局：路线 a 把权重全收集起来算精确范数并把半径写进检查点，虽能保证数学正确，却推高显存峰值并破坏检查点兼容性；路线 b 在本地无状态地各自归一化，虽然没有通信开销，却立刻失去 TP/GTP 切分不变性并被填充行污染。 -->

# Observed property: disjoint shard dots sum and weights self-encode R
%% beat: observation
![Observed properties: FP32 scalar inner-product linearity and self-encoded radius R](figures/m2_08_obs_verify.png){full}
<!-- notes: PR #6422 的设计建立在两条清晰可验证的几何性质之上（注：吞吐与收敛曲线尚未在该 PR 中实测）。性质一，Frobenius 内积对互不相交的有效分片具有严格可加性，只需传一个 FP32 标量而非整块矩阵；性质二，由于每步更新后权重都被拉回半径 R，模型权重本身已经天然编码了 R，因此检查点无需额外存储任何标量状态。 -->

# Insight: reduce unpadded Cartesian shards lazily with ephemeral radii
%% beat: insight
![Before: local norms or saved state vs Ours: shard-exact FP32 scalar reduce + ephemeral R](figures/m2_09_insight.png){full}
> ==Shard-exact Hyperball retraction== sums FP32 unpadded inner products across unique `(tp, gtp_remat)` axes and rebuilds `R` lazily from weights
<!-- notes: 由此引出核心架构洞察：用极轻量的 FP32 标量笛卡尔规约替代全矩阵收集，严格排除填充行与 DP 副本轴；同时把采样半径从持久化优化器状态中彻底剥离，改为首次更新时从主权重惰性测量、加载检查点后自动失效重建，并用 torch.where 消除步内主机同步。 -->

# Three challenges for shard-exact Hyperball retraction in MCore
%% beat: challenges
- ❶ Sum exact logical norms & inner products across TP, GTP, and CPU/CUDA → ==Shard-Exact Inner Product==
- ❷ Normalize updates & project `MuonHT` tangents with zero `.item()` syncs → ==Zero-Sync Hyperball Hooks==
- ❸ Reconstruct sampled radii across reloads & mixed precision without DCP state → ==Stateless Radius Lifecycle==
<!-- notes: 把“分片精确的超球面回缩”工程化落入 Megatron-Core，需要拆解为三个相互衔接的挑战：第一，跨 TP、专家 TP 与 GTP-remat 的精确 FP32 内积与填充裁剪；第二，MuonH 前后置钩子与 MuonHT 动量前切空间投影的无同步实现；第三，兼容混合精度、LayerWise 包装与模型重载的无状态半径生命周期。 -->

# MuonH and MuonHT extend TensorParallelMuon via three layers
%% beat: overview
![Overview: muon_h_initialization, logical_frobenius_inner_product, and TensorParallelMuonH/HT](figures/m2_10_overview.png){full}
<!-- notes: 这是 PR #6422 在 Megatron-Core 中的三层协同架构总览。左侧对应挑战三：初始化模块 muon_h_initialization 与包装器负责按逻辑扇入初始化矩阵，并维护无检查点状态的临时半径缓存；中间对应挑战一：tensor_parallel/utils.py 提供截断填充且跳过副本轴的精确标量内积工具；右侧对应挑战二：TensorParallelMuonH 与 MuonHT 继承 TensorParallelMuon，通过 --optimizer muon_h 或 muon_ht（配合 --weight-decay 0）介入更新流程。 -->

# ❶ logical_frobenius_inner_product masks padding and skips replicas
%% beat: mechanism
![Quest 1 step 1: slice _unpadded_rows and compute FP32 local inner product](figures/m2_11_q1_mech_s1.png){full}
--
![Quest 1 step 2: sequential all_reduce over tp and gtp_remat with CUDA staging](figures/m2_11_q1_mech_s2.png){full}
--
![Quest 1 step 3: exclude DP replicas for exact global norm and inner product](figures/m2_11_q1_mech_s3.png){full}
<!-- notes: 来看挑战一的三步精确规约。第一步，_unpadded_rows() 依据 gtp_group 大小和 pad_length 算出当前 Rank 的有效行数，直接截掉 g1 底部 2 行填充后做 FP32 局部点积。第二步，get_parameter_shard_groups 依据 tensor_model_parallel 标志只挑出真实切分的 tp/expt_tp 与 gtp_remat 组（避免 TE 误标和共享组重复累加），若 CPU 分片遇到 NCCL 组则仅把标量临时搬上 CUDA 规约。第三步，全程跳过 DP 副本轴，把精确全局标量传回原设备。 -->

# ❷ MuonH retracts to R; MuonHT projects raw gradients first
%% beat: mechanism
![Quest 2 step 1: MuonHT projects raw gradient onto tangent space and restores p.grad](figures/m2_12_q2_mech_s1.png){full}
--
![Quest 2 step 2: pre_weight_update_fn_inplace rescales U_t to R via torch.where](figures/m2_12_q2_mech_s2.png){full}
--
![Quest 2 step 3: post_weight_update_fn_inplace retracts updated weights back to radius R](figures/m2_12_q2_mech_s3.png){full}
<!-- notes: 来看挑战二的更新与回缩流水线。第一步，仅在 MuonHT 中运行：在进入动量与 Newton-Schulz 之前，利用逻辑内积计算正交切向梯度 G_tangent，临时赋给 p.grad 后再通过 try-finally 完好恢复原始梯度对象。第二步，在 Emerging Optimizers 的 pre_weight_update_fn_inplace 钩子里把正交更新 U_t 的填充行清零，并以 torch.where 对比 muon_h_eps=1e-15，无同步地将其范数缩放到 R。第三步，post_weight_update_fn_inplace 把更新后的权重再次清零填充并精确回缩到超球面 R。 -->

# ❸ Ephemeral radii rebuild from restored weights across wrappers
%% beat: mechanism
![Quest 3 step 1: model-side fan-in N(0, 1/d_in) or explicit radius init](figures/m2_13_q3_mech_s1.png){full}
--
![Quest 3 step 2: lazy radius discovery on step 1 with explicit pg_collection](figures/m2_13_q3_mech_s2.png){full}
--
![Quest 3 step 3: load_state_dict and reload_model_params clear _hyperball_radii](figures/m2_13_q3_mech_s3.png){full}
<!-- notes: 挑战三解决无检查点状态下的半径一致性。第一步，模型初始化阶段 muon_h_initialization 按未切分逻辑扇入 d_in 采样 N(0, 1/d_in)（或按 --muon-h-radius 缩放）并同步写入 _high_precision_init_val；若跳过初始化则原样保留恢复权重。第二步，首次优化器步时从主权重惰性测量并缓存半径，且强制传入显式 ProcessGroupCollection 拒绝全局回退。第三步，无论是加载优化器状态还是 MuonHFloat16/FP32 包装器重载模型参数，都会清空 _hyperball_radii 以便从恢复后的权重自动重建精确半径。 -->

# End-to-end MuonHT step on a 4-rank TP=2 x GTP=2 shard
%% beat: together
![Putting it together: 4-rank TP=2 x GTP=2 MuonHT step timeline](figures/m2_14_together.png){full}
<!-- notes: 最后把全流程串成 4 卡 TP=2 x GTP=2 的单步时间轴。先由 g0（4x2）与 g1（2x2 有效行 + 2 填充行）共同通过一次 TP+GTP 标量规约算出切空间梯度；接着交给标准的 TensorParallelMuon 完成动量与 Newton-Schulz；随后 pre-update 钩子再次通过标量规约把 U_t 缩放到 R 并保护 g1 填充为 0；最后 post-update 钩子把更新后权重拉回球面并恢复原始 param.grad。 -->

# Validation covers 18 CPU/Gloo specs and CI CUDA; throughput unmeasured
%% beat: results
- **Verified locally (EOpt v0.5.0)**: `18` CPU & 4-rank Gloo specs pass (`TP`/`GTP` norm parity, bit-exact replay, model-only reload)
- **CI checks**: lint, determinism, byte-compile pass; CI runs CUDA (`48` advisory mypy diagnostics)
- !!GPU throughput, step latency & loss curves: NOT measured yet in PR #6422!!
<!-- notes: 实证与测试覆盖边界必须交代清楚：PR #6422 在 Emerging Optimizers v0.5.0 环境下本地通过了 18 类覆盖极严密的单测与 4 卡 Gloo TP/GTP 分片对齐测试，验证了逐位回放确定性与只读模型重载重建半径的正确性，CUDA 测例由 GitHub CI 负责。然而，端到端 GPU 步时开销、标量 all-reduce 延迟以及大模型预训练收敛曲线均尚未在该 PR 中实测公布。 -->

# Explicit ProcessGroupCollection required; weight decay must be zero
%% beat: limits
- **Strict constraints**: `--weight-decay 0` mandatory (scheduled decay raises `ValueError`); `pg_collection` must be explicit (no `use_mpu_process_groups` fallback)
- **Numerical safety**: `muon_h_eps=1e-15` rejects near-zero init norms and guards division via `torch.where`
- **Scope**: Applies to 2D non-embedding matrices (`is_muon_parameter`); scalar params fall back to `adam` or `lion` (`--muon-scalar-optimizer`)
<!-- notes: 使用约束与限制包括：必须将权重衰减设为 0（任何调度引入的非零 decay 都会在步进校验时被拦截报错）；初始化与优化器构建必须显式传入 ProcessGroupCollection；范数下限默认 muon_h_eps=1e-15 用于拦截至零初始化和防除零。此外，该约束仅作用于二维非嵌入矩阵，其余标量、偏置和层归一化参数仍路由至 Adam 或 Lion 回退路径。 -->

# Summary: shard-exact Hyperball retraction brings MuonH/HT to MCore
%% beat: summary
%% qr: https://github.com/NVIDIA/Megatron-LM/pull/6422
- **Pain & Insight**: Local norms break TP/GTP; reduce unpadded shards, rebuild `R` lazily
- **❶ Shard-exact norm**: `logical_frobenius_inner_product` sums `tp` + `gtp_remat`, skips DP/padding
- **❷ Zero-sync hooks**: `MuonH`/`HT` pre/post hooks + pre-NS tangent without `.item()`
- **❸ Stateless lifecycle**: `18` specs verified; !!throughput & loss unmeasured yet!!
<!-- notes: 总结全篇：针对 Megatron-Core 二维分片矩阵的 Hyperball 优化器支持，PR #6422 通过裁剪 GTP 填充并仅对 tp 与 gtp_remat 组做 FP32 标量内积规约，保证了任意并行拓扑下的超球面数学等价性；通过无同步 pre/post 钩子与动量前切空间投影实现 MuonH 与 MuonHT；并借助权重自编码半径实现零检查点状态开销与模型重载重建。当前正确性与确定性已获 18 项单测验证，端到端训练吞吐与收敛曲线尚待后续实测。 -->
